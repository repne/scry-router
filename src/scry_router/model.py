"""ScryModel: Unified zero-decode multi-hop prefill engine for Scry v1 & v2 (including truncated variants)."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scry_router.attention import (
    TailAttentionCollector,
    build_cand_bi_attention_mapping,
    ensure_qwen35_cpu_fallback,
    get_qwen35_text_backbone,
    renormalize_tail_attention,
)
from scry_router.calibration import _stable_sigmoid
from scry_router.config import (
    TAIL_IDX_SUFF,
    VALID_BRIDGE_ANCHOR_MODES,
    ResolvedCalibrationProfile,
    ScryConfig,
    resolve_calibration_profile,
)
from scry_router.decoders import (
    ADA_CFG,
    GLR_BM25,
    decode_glr_spans_per_candidate,
    extract_adasparse_kept,
)
from scry_router.heads import ScryHeads, load_scry_heads_state, select_dynamic_k
from scry_router.registry import is_offline_env, resolve_checkpoint_path
from scry_router.set_head import (
    LinkSetHead,
    SetHeadOutputs,
    decode_from_log_probs,
    load_set_head_state,
)
from scry_router.tokens import ScryInputPacker, collate_packed_pools


class ScryModel(nn.Module):
    """Zero-decode multi-hop prefill engine wrapping Qwen3.5 hybrid backbones (v1, v2, and truncated)."""

    def __init__(
        self,
        backbone_lm: nn.Module,
        tokenizer: Any,
        config: ScryConfig,
    ) -> None:
        super().__init__()
        ensure_qwen35_cpu_fallback()
        self.config = config
        self.name = f"scry_{config.scry_version}_{Path(config.model_id).name}_{config.order_mode}"
        self.tokenizer = tokenizer
        self.lm = backbone_lm
        self.backbone = get_qwen35_text_backbone(backbone_lm)

        if hasattr(self.lm, "config"):
            self.lm.config.use_cache = False

        self.config.sentinel_ids = tuple(int(x) for x in config.sentinel_ids)
        self._forward_lock = threading.RLock()
        self.collector = TailAttentionCollector.attach(self.lm)

        text_cfg = getattr(self.backbone, "config", None) or getattr(
            self.lm.config, "text_config", self.lm.config
        )
        self.hidden_size = int(text_cfg.hidden_size)
        self.vocab_size = int(text_cfg.vocab_size)
        self.num_layers = len(self.backbone.layers)

        self.heads = ScryHeads(
            hidden_size=self.hidden_size,
            num_full_layers=self.collector.num_full_layers,
            num_heads_per_layer=self.collector.num_attention_heads,
            top_m=config.top_m,
            pool_tau=config.pool_tau,
            suff_hidden_dim=config.suff_hidden_dim,
            suff_dropout=config.suff_dropout,
        )

        # Scry v2: Link-driven Top-8 (162-subset) Head 1B.
        self.set_head: Optional[LinkSetHead] = None
        if config.use_set_head:
            n_full = self.collector.num_full_layers
            if n_full < 2:
                raise ValueError(
                    f"Scry v2 LinkSetHead requires at least 2 FullAttn layers "
                    f"(got {n_full} with num_layers={self.num_layers}). "
                    "Pass a larger num_layers or set use_set_head=False."
                )
            link_slots = tuple(range(n_full - 2, n_full))
            self.collector.capture_qk_slots = link_slots
            self.set_head = LinkSetHead(
                hidden_size=self.hidden_size,
                num_link_layers=len(link_slots),
                num_q_heads=self.collector.num_attention_heads,
                m=config.set_top_m,
                max_size=config.set_max_size,
                link_tokens=config.set_link_tokens,
                d_set=config.set_d_model,
                n_set_heads=config.set_n_heads,
                n_set_layers=config.set_n_layers,
            )

        self.packer = ScryInputPacker(
            tokenizer=tokenizer,
            sentinel_ids=self.config.sentinel_ids,
            order_mode=config.order_mode,
            max_cand_tokens=config.max_cand_tokens,
            max_query_tokens=config.max_query_tokens,
        )
        self.bidir_ensemble: bool = False
        self.calibration_profiles: Optional[Dict[str, Any]] = None

    def resolve_calibration_profile(
        self,
        calibration_profile: str = "default",
        set_card_bias: Optional[Sequence[float]] = None,
    ) -> ResolvedCalibrationProfile:
        """Resolve non-mutating runtime calibration overrides across Heads 1A, 1B, and 2."""
        return resolve_calibration_profile(
            base_card_bias=self.set_card_bias,
            calibration_profile=calibration_profile,
            set_card_bias=set_card_bias,
            checkpoint_profiles=self.calibration_profiles,
            has_set_head=(self.set_head is not None),
            num_layers=self.num_layers,
            hidden_size=self.hidden_size,
            order_mode=self.config.order_mode,
            default_min_dynamic_k=self.config.min_dynamic_k,
            default_max_dynamic_k=self.config.max_dynamic_k,
            max_size=self.set_head.max_size if self.set_head is not None else self.config.set_max_size,
        )

    @staticmethod
    def _load_calibration_profiles_json(cdir: Path) -> Optional[Dict[str, Any]]:
        cp_path = cdir / "calibration_profiles.json"
        if not cp_path.is_file():
            return None
        with open(cp_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None

    @property
    def version(self) -> str:
        """Return `'v2'` if v2 features are enabled, else `'v1'`."""
        return self.config.scry_version

    @property
    def tau_sel(self) -> float:
        return float(self.heads.tau_sel.detach().cpu().item())

    @property
    def tau_stop(self) -> float:
        return float(self.heads.tau_stop.detach().cpu().item())

    @property
    def set_temperature(self) -> float:
        if self.set_head is None:
            return 1.0
        return float(self.set_head.set_temperature.detach().cpu().item())

    @property
    def set_card_bias(self) -> List[float]:
        if self.set_head is None:
            return [0.0, 0.0, 0.0, 0.0]
        return [float(x) for x in self.set_head.set_card_bias.detach().float().cpu().tolist()]

    @property
    def pad_token_id(self) -> int:
        pid = getattr(self.tokenizer, "pad_token_id", None)
        if pid is None:
            pid = getattr(self.tokenizer, "eos_token_id", 0)
        return int(pid or 0)

    @property
    def device(self) -> torch.device:
        return next(self.backbone.parameters()).device

    @property
    def backbone_dtype(self) -> torch.dtype:
        return next(self.backbone.parameters()).dtype

    @classmethod
    def from_pretrained(
        cls,
        path_or_model: str | Path,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device | str] = None,
        revision: Optional[str] = None,
        cache_dir: Optional[str | Path] = None,
        token: Optional[str | bool] = None,
        local_files_only: Optional[bool] = None,
        tokenizer: Optional[Any] = None,
        num_layers: Optional[int] = None,
        use_set_head: Optional[bool] = None,
    ) -> "ScryModel":
        """Load any Scry v1, v2, or layer-truncated checkpoint (local dir, preset alias, or HF repo ID)."""
        ckpt_dir = resolve_checkpoint_path(
            path_or_model,
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            local_files_only=local_files_only,
        )
        from scry_router.quantization import is_quantized_checkpoint_dir, load_quantized_checkpoint

        offline = is_offline_env() if local_files_only is None else bool(local_files_only)
        if is_quantized_checkpoint_dir(ckpt_dir):
            return load_quantized_checkpoint(
                ckpt_dir,
                device=device,
                dtype=dtype,
                tokenizer=tokenizer,
                local_files_only=offline,
                num_layers=num_layers,
                use_set_head=use_set_head,
            )
        return cls.from_checkpoint(
            ckpt_dir,
            dtype=dtype,
            device=device,
            local_files_only=offline,
            tokenizer=tokenizer,
            num_layers=num_layers,
            use_set_head=use_set_head,
        )

    def _run_backbone_core(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        tail_positions: torch.Tensor,
        cand_token_mask: torch.Tensor,
        token_to_cand: Optional[torch.Tensor] = None,
        query_starts: Optional[torch.Tensor] = None,
        return_v2_extras: bool = False,
        cand_bi_use_flex: Optional[bool] = None,
    ) -> Any:
        use_flex = (
            bool(self.config.cand_bi_use_flex)
            if cand_bi_use_flex is None
            else bool(cand_bi_use_flex)
        )
        if self.config.order_mode == "cand_bi_fullattn":
            if token_to_cand is None or query_starts is None:
                raise ValueError("cand_bi_fullattn requires token_to_cand and query_starts")
            model_attn_mask: Any = build_cand_bi_attention_mapping(
                token_to_cand=token_to_cand,
                query_starts=query_starts,
                attention_mask_2d=attention_mask,
                dtype=self.backbone_dtype,
                attn_implementation=self.config.attn_implementation,
                use_flex=use_flex,
            )
        else:
            model_attn_mask = (
                attention_mask
                if (attention_mask is not None and bool((attention_mask == 0).any()))
                else None
            )

        self.collector.begin(tail_positions=tail_positions, attention_mask_2d=attention_mask)
        try:
            outputs = self.backbone(
                input_ids=input_ids,
                attention_mask=model_attn_mask,
                use_cache=False,
                return_dict=True,
            )
            attn_tail_layers = self.collector.finish()
            qk_layers = self.collector.pop_captured_qk() if self.collector.capture_qk_slots else []
        except Exception:
            self.collector.active = False
            self.collector.captured_qk = {}
            raise

        last_hidden = outputs.last_hidden_state
        bsz = last_hidden.shape[0]
        suff_pos = tail_positions[:, TAIL_IDX_SUFF]
        batch_idx = torch.arange(bsz, device=last_hidden.device)
        h_suff = last_hidden[batch_idx, suff_pos, :]

        r, _ = renormalize_tail_attention(attn_tail_layers, cand_token_mask)
        if return_v2_extras:
            return r, h_suff, attn_tail_layers, last_hidden, qk_layers
        return r, h_suff, attn_tail_layers

    @torch.inference_mode()
    def predict_pool(
        self,
        question: str,
        candidates: Sequence[Any],
        bm25: Optional[Any] = None,
        ada_cfg: Optional[Dict[str, Any]] = None,
        glr_cfg: Optional[Dict[str, Any]] = None,
        bidir_ensemble: Optional[bool] = None,
        cand_bi_use_flex: Optional[bool] = None,
        decode_spans: bool = True,
        bridge_anchor_mode: Optional[str] = None,
        return_token_scores: bool = False,
        calibration_profile: str = "default",
        set_card_bias: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """Single zero-decode prefill pass returning candidate scores, sufficiency, bridge terms & v2 set outputs."""
        with self._forward_lock:
            self.eval()
            return self._predict_pool_impl(
                question=question,
                candidates=candidates,
                bm25=bm25,
                ada_cfg=ada_cfg,
                glr_cfg=glr_cfg,
                bidir_ensemble=bidir_ensemble,
                cand_bi_use_flex=cand_bi_use_flex,
                decode_spans=decode_spans,
                bridge_anchor_mode=bridge_anchor_mode,
                return_token_scores=return_token_scores,
                calibration_profile=calibration_profile,
                set_card_bias=set_card_bias,
            )

    @staticmethod
    def _empty_pool_result(
        return_token_scores: bool = False,
        effective_tau_stop: Optional[float] = None,
        set_decode_utility: str = "bayes_f1",
    ) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "scores": [],
            "probs": [],
            "selected_dynamic": [],
            "p_sufficient": 0.0,
            "suff_logit": -1e4,
            "stop_search": False,
            "set_decode_utility": str(set_decode_utility),
            "bridge_terms": [],
            "spans": [],
        }
        if effective_tau_stop is not None:
            out["effective_tau_stop"] = float(effective_tau_stop)
        if return_token_scores:
            out["per_cand_token_scores"] = {}
        return out

    def _compute_effective_suff(
        self,
        suff_logit: float,
        default_p_suff: float,
        cal: ResolvedCalibrationProfile,
    ) -> Tuple[float, float, bool]:
        eff_tau_stop = (
            float(cal.tau_stop)
            if cal.tau_stop is not None
            else float(self.heads.tau_stop.detach().cpu().item())
        )
        if cal.suff_temperature is None and cal.suff_bias is None:
            p_suff = float(default_p_suff)
        else:
            eff_temp = max(
                float(cal.suff_temperature)
                if cal.suff_temperature is not None
                else float(self.heads.suff_temperature.detach().cpu().item()),
                1e-3,
            )
            eff_bias = (
                float(cal.suff_bias)
                if cal.suff_bias is not None
                else float(self.heads.suff_bias.detach().cpu().item())
            )
            p_suff = _stable_sigmoid((float(suff_logit) + eff_bias) / eff_temp)
        return p_suff, eff_tau_stop, bool(p_suff >= eff_tau_stop)

    def _predict_pool_impl(
        self,
        question: str,
        candidates: Sequence[Any],
        bm25: Optional[Any] = None,
        ada_cfg: Optional[Dict[str, Any]] = None,
        glr_cfg: Optional[Dict[str, Any]] = None,
        bidir_ensemble: Optional[bool] = None,
        cand_bi_use_flex: Optional[bool] = None,
        decode_spans: bool = True,
        bridge_anchor_mode: Optional[str] = None,
        return_token_scores: bool = False,
        calibration_profile: str = "default",
        set_card_bias: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        eff_anchor_mode = (
            self.config.bridge_anchor_mode if bridge_anchor_mode is None else str(bridge_anchor_mode)
        )
        if eff_anchor_mode not in VALID_BRIDGE_ANCHOR_MODES:
            raise ValueError(
                f"Invalid bridge_anchor_mode={eff_anchor_mode!r}; expected one of {VALID_BRIDGE_ANCHOR_MODES}"
            )
        cal = self.resolve_calibration_profile(
            calibration_profile=calibration_profile,
            set_card_bias=set_card_bias,
        )
        eff_tau_stop_val = (
            float(cal.tau_stop)
            if cal.tau_stop is not None
            else float(self.heads.tau_stop.detach().cpu().item())
        )
        dev = self.device
        use_bidir = self.bidir_ensemble if bidir_ensemble is None else bool(bidir_ensemble)
        k_count = len(candidates)

        if k_count == 0:
            return self._empty_pool_result(
                return_token_scores=return_token_scores,
                effective_tau_stop=eff_tau_stop_val,
                set_decode_utility=cal.set_decode_utility,
            )

        if use_bidir and k_count >= 1:
            packed_fwd = self.packer.pack_inference(question, candidates, perm=list(range(k_count)))
            packed_rev = self.packer.pack_inference(
                question, candidates, perm=list(range(k_count - 1, -1, -1))
            )
            batch = collate_packed_pools([packed_fwd, packed_rev], pad_token_id=self.pad_token_id)
            packed = packed_fwd
            bsz = 2
        else:
            packed = self.packer.pack_inference(question, candidates)
            packed_rev = None
            batch = collate_packed_pools([packed], pad_token_id=self.pad_token_id)
            bsz = 1

        input_ids = batch["input_ids"].to(dev)
        attention_mask = batch["attention_mask"].to(dev)
        cand_token_mask = batch["cand_token_mask"].to(dev)
        tail_positions = batch["tail_positions"].to(dev)
        cand_valid_mask = batch["cand_valid_mask"].to(dev)
        token_to_cand = batch["token_to_cand"].to(dev)
        query_starts = batch["query_starts"].to(dev)

        last_hidden = None
        qk_layers: List[Tuple[torch.Tensor, torch.Tensor]] = []
        if self.set_head is not None:
            r, h_suff, _, last_hidden, qk_layers = self._run_backbone_core(
                input_ids=input_ids,
                attention_mask=attention_mask,
                tail_positions=tail_positions,
                cand_token_mask=cand_token_mask,
                token_to_cand=token_to_cand,
                query_starts=query_starts,
                return_v2_extras=True,
                cand_bi_use_flex=cand_bi_use_flex,
            )
        else:
            r, h_suff, _ = self._run_backbone_core(
                input_ids=input_ids,
                attention_mask=attention_mask,
                tail_positions=tail_positions,
                cand_token_mask=cand_token_mask,
                token_to_cand=token_to_cand,
                query_starts=query_starts,
                cand_bi_use_flex=cand_bi_use_flex,
            )

        head_out = self.heads(
            r=r,
            h_suff=h_suff,
            cand_token_mask=cand_token_mask,
            cand_spans=batch["cand_spans"],
            cand_valid_mask=cand_valid_mask,
            token_to_cand=token_to_cand,
        )

        set_out: Optional[SetHeadOutputs] = None
        if self.set_head is not None and last_hidden is not None:
            set_out = self.set_head(
                h_last=last_hidden,
                h_suff=h_suff,
                s_t=head_out.s_t,
                cand_scores=head_out.cand_scores,
                cand_valid_mask=cand_valid_mask,
                token_to_cand=token_to_cand,
                qk_layers=qk_layers,
                num_key_value_groups=self.collector.num_key_value_groups,
                scaling=self.collector.scaling,
                card_bias_override=cal.set_card_bias,
                temperature_override=cal.set_temperature,
            )

        if use_bidir and bsz == 2:
            s_fwd = head_out.cand_scores[0, :k_count]
            s_rev = torch.flip(head_out.cand_scores[1, :k_count], dims=[0])
            cand_scores_avg = 0.5 * (s_fwd + s_rev)
            max_sc = (
                cand_scores_avg.max()
                if cand_scores_avg.numel() > 0
                else cand_scores_avg.new_tensor(0.0)
            )
            member_logits_avg = (
                self.heads.alpha_0 * cand_scores_avg
                + self.heads.alpha_1 * (cand_scores_avg - max_sc)
                + self.heads.beta_0
            )
            member_probs_avg = torch.sigmoid(member_logits_avg)

            suff_logit_t = 0.5 * (head_out.suff_logits[0] + head_out.suff_logits[1])
            temp = self.heads.suff_temperature.clamp(min=1e-3)
            p_suff_t = torch.sigmoid((suff_logit_t + self.heads.suff_bias) / temp)

            scores = [float(x) for x in cand_scores_avg.detach().cpu().tolist()]
            probs = [float(x) for x in member_probs_avg.detach().cpu().tolist()]
            default_p_suff = float(p_suff_t.detach().cpu().item())
            suff_logit = float(suff_logit_t.detach().cpu().item())
        else:
            scores = [float(x) for x in head_out.cand_scores[0].detach().cpu().tolist()]
            probs = [float(x) for x in head_out.member_probs[0].detach().cpu().tolist()]
            default_p_suff = float(head_out.suff_probs[0].detach().cpu().item())
            suff_logit = float(head_out.suff_logits[0].detach().cpu().item())

        p_suff, tau_stop, stop_search = self._compute_effective_suff(
            suff_logit=suff_logit,
            default_p_suff=default_p_suff,
            cal=cal,
        )
        tau_sel = (
            float(cal.tau_sel)
            if cal.tau_sel is not None
            else float(self.heads.tau_sel.detach().cpu().item())
        )

        selected_dynamic = select_dynamic_k(
            scores=scores,
            probs=probs,
            tau_sel=tau_sel,
            min_k=cal.min_dynamic_k,
            max_k=cal.max_dynamic_k,
        )

        out_dict: Dict[str, Any] = {
            "scores": scores,
            "probs": probs,
            "selected_dynamic": selected_dynamic,
            "p_sufficient": p_suff,
            "suff_logit": suff_logit,
            "stop_search": stop_search,
            "effective_tau_stop": tau_stop,
            "set_decode_utility": cal.set_decode_utility,
            "bridge_terms": [],
            "spans": [],
        }

        if decode_spans or return_token_scores:
            top4_anchors = sorted(range(k_count), key=lambda i: (-scores[i], i))[: min(4, k_count)]
            anchor_cands = top4_anchors if eff_anchor_mode == "top4" else list(selected_dynamic)
            target_cands = list(range(k_count)) if return_token_scores else anchor_cands

            span_chunks_map: Dict[int, torch.Tensor] = {}
            cs_map: Dict[int, List[Tuple[int, int]]] = {}
            if use_bidir and bsz == 2 and packed_rev is not None:
                span_fwd = head_out.span_logits[0].detach().float().cpu()
                span_rev = head_out.span_logits[1].detach().float().cpu()
                for c_idx in target_cands:
                    s0, e0 = packed.cand_token_spans[c_idx]
                    s1, e1 = packed_rev.cand_token_spans[k_count - 1 - c_idx]
                    n_tok = min(max(0, e0 - s0), max(0, e1 - s1))
                    span_chunks_map[c_idx] = (
                        0.5 * (span_fwd[s0 : s0 + n_tok] + span_rev[s1 : s1 + n_tok])
                        if n_tok > 0
                        else torch.zeros((0,), dtype=torch.float32)
                    )
                    cs_map[c_idx] = packed.cand_char_spans[c_idx][:n_tok]
            else:
                span_row = head_out.span_logits[0].detach().float().cpu()
                for c_idx in target_cands:
                    s_idx, e_idx = packed.cand_token_spans[c_idx]
                    span_chunks_map[c_idx] = (
                        span_row[s_idx:e_idx]
                        if e_idx > s_idx
                        else torch.zeros((0,), dtype=torch.float32)
                    )
                    cs_map[c_idx] = packed.cand_char_spans[c_idx]

            if decode_spans:
                kept_terms, spans = self._decode_head3_anchors(
                    question=question,
                    anchor_cands=anchor_cands,
                    sel_texts=[packed.cand_texts[int(c)] for c in anchor_cands],
                    sel_cs_list=[cs_map[int(c)] for c in anchor_cands],
                    sel_span_chunks=[span_chunks_map[int(c)] for c in anchor_cands],
                    bm25=bm25,
                    ada_cfg=ada_cfg,
                    glr_cfg=glr_cfg,
                )
                out_dict["bridge_terms"] = kept_terms
                out_dict["spans"] = spans
            if return_token_scores:
                out_dict["per_cand_token_scores"] = {
                    int(c): {
                        "cand_idx": int(c),
                        "text": packed.cand_texts[c],
                        "char_spans": cs_map[c],
                        "span_logits": span_chunks_map[c].tolist(),
                    }
                    for c in range(k_count)
                }

        if self.set_head is not None and set_out is not None:
            if use_bidir and bsz == 2:
                self._attach_bidir_set_outputs(
                    out_dict,
                    set_out=set_out,
                    k_count=k_count,
                    scores_avg=scores,
                    temperature_override=cal.set_temperature,
                    utility=cal.set_decode_utility,
                )
            else:
                self._attach_set_outputs(
                    out_dict, set_out, row=0, utility=cal.set_decode_utility
                )
        return out_dict

    def _decode_head3_anchors(
        self,
        *,
        question: str,
        anchor_cands: Sequence[int],
        sel_texts: Sequence[str],
        sel_cs_list: Sequence[List[Tuple[int, int]]],
        sel_span_chunks: Sequence[torch.Tensor],
        bm25: Optional[Any] = None,
        ada_cfg: Optional[Dict[str, Any]] = None,
        glr_cfg: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Tuple[str, float]], List[Dict[str, Any]]]:
        sel_attn_list: List[np.ndarray] = []
        chunk_lens = [int(ch.numel()) for ch in sel_span_chunks]
        if sum(chunk_lens) > 0:
            cat_logits = torch.cat([ch for ch in sel_span_chunks if ch.numel() > 0], dim=0)
            cat_attn = F.softmax(cat_logits, dim=-1).numpy().astype(np.float32)
            offset = 0
            for ln in chunk_lens:
                if ln > 0:
                    sel_attn_list.append(cat_attn[offset : offset + ln])
                    offset += ln
                else:
                    sel_attn_list.append(np.zeros((0,), dtype=np.float32))
        else:
            sel_attn_list = [np.zeros((0,), dtype=np.float32) for _ in chunk_lens]

        ada_params = dict(ADA_CFG)
        if ada_cfg:
            ada_params.update(ada_cfg)
        kept_terms, _, _ = extract_adasparse_kept(
            question=question,
            p_texts=sel_texts,
            cs_list=sel_cs_list,
            attn_list=sel_attn_list,
            bm25=bm25,
            k_max=int(ada_params["k_max"]),
            alpha_mass=float(ada_params["alpha_mass"]),
            tau_rel=float(ada_params["tau_rel"]),
            w_right=int(ada_params["w_right"]),
            exclude_q=bool(ada_params["exclude_q"]),
        )

        glr_params = dict(GLR_BM25)
        if glr_cfg:
            glr_params.update(glr_cfg)
        raw_spans = decode_glr_spans_per_candidate(
            p_texts=sel_texts,
            cs_list=sel_cs_list,
            attn_list=sel_attn_list,
            cand_indices=list(range(len(anchor_cands))),
            tau0=float(glr_params["tau0"]),
            beta_open=float(glr_params["beta_open"]),
            beta_len=float(glr_params["beta_len"]),
            max_len=int(glr_params["max_len"]),
            w_right_pre=int(glr_params["w_right_pre"]),
        )
        spans: List[Dict[str, Any]] = []
        for sp in raw_spans:
            sp_mapped = dict(sp)
            sp_mapped["cand_idx"] = int(anchor_cands[int(sp["cand_idx"])])
            spans.append(sp_mapped)
        return kept_terms, spans

    def _attach_set_outputs(
        self,
        out_dict: Dict[str, Any],
        set_out: SetHeadOutputs,
        row: int,
        utility: str = "bayes_f1",
    ) -> None:
        assert self.set_head is not None
        out_dict.update(self.set_head.decode(set_out, row=row, utility=utility))
        out_dict["subset_logits_162"] = [
            float(x) for x in set_out.subset_logits[row].detach().float().cpu().tolist()
        ]

    def _attach_bidir_set_outputs(
        self,
        out_dict: Dict[str, Any],
        set_out: SetHeadOutputs,
        k_count: int,
        scores_avg: Sequence[float],
        temperature_override: Optional[float] = None,
        utility: str = "bayes_f1",
    ) -> None:
        assert self.set_head is not None
        tables = self.set_head.tables
        t_set = max(
            float(temperature_override)
            if temperature_override is not None
            else float(self.set_head.set_temperature.detach().cpu().item()),
            1e-4,
        )
        m_slots = int(tables.m)
        orig_prob_sum: Dict[Tuple[int, ...], float] = {}

        perms = [list(range(k_count)), list(range(k_count - 1, -1, -1))]
        for row_idx, perm in enumerate(perms):
            lp = set_out.log_probs[row_idx].detach().float().cpu()
            valid = set_out.subset_valid[row_idx].detach().bool().cpu()
            pi_row = [int(x) for x in set_out.pi[row_idx].detach().cpu().tolist()]
            pr = torch.softmax(lp.masked_fill(~valid, float("-inf")), dim=-1).numpy()
            for s_idx, sub_slots in enumerate(tables.subsets):
                if not bool(valid[s_idx].item()):
                    continue
                p_val = float(pr[s_idx])
                if p_val <= 0.0:
                    continue
                orig_sub = tuple(sorted(int(perm[pi_row[r]]) for r in sub_slots))
                orig_prob_sum[orig_sub] = orig_prob_sum.get(orig_sub, 0.0) + 0.5 * p_val

        order_avg = sorted(range(k_count), key=lambda j: (-float(scores_avg[j]), j))
        top_m_orig = order_avg[: min(m_slots, k_count)]
        n_valid = len(top_m_orig)

        n_sub = tables.n_subsets
        probs_162 = np.zeros(n_sub, dtype=np.float64)
        valid_162 = np.zeros(n_sub, dtype=bool)
        for s_idx, sub_slots in enumerate(tables.subsets):
            if all(r < n_valid for r in sub_slots):
                valid_162[s_idx] = True
                orig_sub = tuple(sorted(top_m_orig[r] for r in sub_slots))
                probs_162[s_idx] = orig_prob_sum.get(orig_sub, 0.0)

        tot_p = float(probs_162.sum())
        if tot_p > 1e-12:
            probs_162 /= tot_p
        else:
            probs_162 = np.where(valid_162, 1.0 / max(1, int(valid_162.sum())), 0.0)

        log_p_162 = np.where(valid_162, np.log(np.clip(probs_162, 1e-12, 1.0)), -1.0e4)
        subset_logits_162 = np.where(valid_162, log_p_162 * t_set, -1.0e4)
        pi_pad = top_m_orig + [0] * max(0, m_slots - n_valid)
        slot_valid_t = torch.tensor([i < n_valid for i in range(m_slots)], dtype=torch.bool)

        dec = decode_from_log_probs(
            log_probs=torch.tensor(log_p_162, dtype=torch.float32),
            subset_valid=torch.tensor(valid_162, dtype=torch.bool),
            pi=torch.tensor(pi_pad, dtype=torch.long),
            slot_valid=slot_valid_t,
            tables=tables,
            utility=utility,
        )
        out_dict.update(dec)
        out_dict["subset_logits_162"] = [float(x) for x in subset_logits_162.tolist()]

    @torch.inference_mode()
    def predict_pool_batch(
        self,
        questions: Sequence[str],
        candidates_list: Sequence[Sequence[Any]],
        *,
        bm25: Optional[Any] = None,
        cand_bi_use_flex: Optional[bool] = None,
        batch_size: int = 16,
        decode_spans: bool = True,
        ada_cfg: Optional[Dict[str, Any]] = None,
        glr_cfg: Optional[Dict[str, Any]] = None,
        bridge_anchor_mode: Optional[str] = None,
        return_token_scores: bool = False,
        calibration_profile: str = "default",
        set_card_bias: Optional[Sequence[float]] = None,
    ) -> List[Dict[str, Any]]:
        """Length-sorted batched inference across multiple pools, scattered back in caller order."""
        eff_anchor_mode = (
            self.config.bridge_anchor_mode if bridge_anchor_mode is None else str(bridge_anchor_mode)
        )
        if eff_anchor_mode not in VALID_BRIDGE_ANCHOR_MODES:
            raise ValueError(
                f"Invalid bridge_anchor_mode={eff_anchor_mode!r}; expected one of {VALID_BRIDGE_ANCHOR_MODES}"
            )
        cal = self.resolve_calibration_profile(
            calibration_profile=calibration_profile,
            set_card_bias=set_card_bias,
        )
        n = len(questions)
        if n == 0:
            return []
        if len(candidates_list) != n:
            raise ValueError(
                f"questions ({n}) and candidates_list ({len(candidates_list)}) length mismatch"
            )

        with self._forward_lock:
            self.eval()
            dev = self.device
            tau_sel = (
                float(cal.tau_sel)
                if cal.tau_sel is not None
                else float(self.heads.tau_sel.detach().cpu().item())
            )
            tau_stop = (
                float(cal.tau_stop)
                if cal.tau_stop is not None
                else float(self.heads.tau_stop.detach().cpu().item())
            )
            results: List[Optional[Dict[str, Any]]] = [None] * n
            non_empty_indices: List[int] = []
            packed_by_idx: Dict[int, Any] = {}
            for i, (q, cands) in enumerate(zip(questions, candidates_list)):
                if len(cands) == 0:
                    results[i] = self._empty_pool_result(
                        return_token_scores=return_token_scores,
                        effective_tau_stop=tau_stop,
                        set_decode_utility=cal.set_decode_utility,
                    )
                else:
                    non_empty_indices.append(i)
                    packed_by_idx[i] = self.packer.pack_inference(str(q), cands)

            order = sorted(
                non_empty_indices, key=lambda i: (len(packed_by_idx[i].input_ids), i)
            )
            bs = max(1, int(batch_size))

            for st in range(0, len(order), bs):
                chunk_idx = order[st : st + bs]
                chunk_packed = [packed_by_idx[i] for i in chunk_idx]
                batch = collate_packed_pools(chunk_packed, pad_token_id=self.pad_token_id)

                input_ids = batch["input_ids"].to(dev)
                attention_mask = batch["attention_mask"].to(dev)
                cand_token_mask = batch["cand_token_mask"].to(dev)
                tail_positions = batch["tail_positions"].to(dev)
                cand_valid_mask = batch["cand_valid_mask"].to(dev)
                token_to_cand = batch["token_to_cand"].to(dev)
                query_starts = batch["query_starts"].to(dev)

                if self.set_head is not None:
                    r, h_suff, _, last_hidden, qk_layers = self._run_backbone_core(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        tail_positions=tail_positions,
                        cand_token_mask=cand_token_mask,
                        token_to_cand=token_to_cand,
                        query_starts=query_starts,
                        return_v2_extras=True,
                        cand_bi_use_flex=cand_bi_use_flex,
                    )
                else:
                    r, h_suff, _ = self._run_backbone_core(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        tail_positions=tail_positions,
                        cand_token_mask=cand_token_mask,
                        token_to_cand=token_to_cand,
                        query_starts=query_starts,
                        cand_bi_use_flex=cand_bi_use_flex,
                    )
                    last_hidden, qk_layers = None, []

                head_out = self.heads(
                    r=r,
                    h_suff=h_suff,
                    cand_token_mask=cand_token_mask,
                    cand_spans=batch["cand_spans"],
                    cand_valid_mask=cand_valid_mask,
                    token_to_cand=token_to_cand,
                )

                set_out: Optional[SetHeadOutputs] = None
                if self.set_head is not None and last_hidden is not None:
                    set_out = self.set_head(
                        h_last=last_hidden,
                        h_suff=h_suff,
                        s_t=head_out.s_t,
                        cand_scores=head_out.cand_scores,
                        cand_valid_mask=cand_valid_mask,
                        token_to_cand=token_to_cand,
                        qk_layers=qk_layers,
                        num_key_value_groups=self.collector.num_key_value_groups,
                        scaling=self.collector.scaling,
                        card_bias_override=cal.set_card_bias,
                        temperature_override=cal.set_temperature,
                    )

                cand_scores_cpu = head_out.cand_scores.detach().float().cpu()
                member_probs_cpu = head_out.member_probs.detach().float().cpu()
                suff_probs_cpu = head_out.suff_probs.detach().float().cpu()
                suff_logits_cpu = head_out.suff_logits.detach().float().cpu()
                span_logits_cpu = (
                    head_out.span_logits.detach().float().cpu()
                    if (decode_spans or return_token_scores)
                    else None
                )

                for row_b, orig_i in enumerate(chunk_idx):
                    pk = chunk_packed[row_b]
                    k_i = len(pk.cand_texts)
                    scores = [float(x) for x in cand_scores_cpu[row_b, :k_i].tolist()]
                    probs = [float(x) for x in member_probs_cpu[row_b, :k_i].tolist()]
                    default_p_suff = float(suff_probs_cpu[row_b].item())
                    suff_logit = float(suff_logits_cpu[row_b].item())
                    p_suff, eff_tau_stop_b, stop_search_b = self._compute_effective_suff(
                        suff_logit=suff_logit,
                        default_p_suff=default_p_suff,
                        cal=cal,
                    )
                    selected_dynamic = select_dynamic_k(
                        scores=scores,
                        probs=probs,
                        tau_sel=tau_sel,
                        min_k=cal.min_dynamic_k,
                        max_k=cal.max_dynamic_k,
                    )
                    out_dict: Dict[str, Any] = {
                        "scores": scores,
                        "probs": probs,
                        "selected_dynamic": selected_dynamic,
                        "p_sufficient": p_suff,
                        "suff_logit": suff_logit,
                        "stop_search": stop_search_b,
                        "effective_tau_stop": eff_tau_stop_b,
                        "set_decode_utility": cal.set_decode_utility,
                        "bridge_terms": [],
                        "spans": [],
                    }
                    if (decode_spans or return_token_scores) and span_logits_cpu is not None:
                        span_row = span_logits_cpu[row_b]
                        top4_anchors = sorted(range(k_i), key=lambda j: (-scores[j], j))[
                            : min(4, k_i)
                        ]
                        anchor_cands = (
                            top4_anchors if eff_anchor_mode == "top4" else list(selected_dynamic)
                        )
                        target_cands = list(range(k_i)) if return_token_scores else anchor_cands
                        span_chunks_map: Dict[int, torch.Tensor] = {}
                        for c_idx in target_cands:
                            s_idx, e_idx = pk.cand_token_spans[c_idx]
                            span_chunks_map[c_idx] = (
                                span_row[s_idx:e_idx]
                                if e_idx > s_idx
                                else torch.zeros((0,), dtype=torch.float32)
                            )
                        if decode_spans:
                            kept_terms, spans = self._decode_head3_anchors(
                                question=str(questions[orig_i]),
                                anchor_cands=anchor_cands,
                                sel_texts=[pk.cand_texts[int(c)] for c in anchor_cands],
                                sel_cs_list=[pk.cand_char_spans[int(c)] for c in anchor_cands],
                                sel_span_chunks=[span_chunks_map[int(c)] for c in anchor_cands],
                                bm25=bm25,
                                ada_cfg=ada_cfg,
                                glr_cfg=glr_cfg,
                            )
                            out_dict["bridge_terms"] = kept_terms
                            out_dict["spans"] = spans
                        if return_token_scores:
                            out_dict["per_cand_token_scores"] = {
                                int(c): {
                                    "cand_idx": int(c),
                                    "text": pk.cand_texts[c],
                                    "char_spans": pk.cand_char_spans[c],
                                    "span_logits": span_chunks_map[c].tolist(),
                                }
                                for c in range(k_i)
                            }

                    if self.set_head is not None and set_out is not None:
                        self._attach_set_outputs(
                            out_dict, set_out, row=row_b, utility=cal.set_decode_utility
                        )
                    results[orig_i] = out_dict

            return [r for r in results if r is not None]

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_dir: str | Path,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device | str] = None,
        local_files_only: bool = True,
        tokenizer: Optional[Any] = None,
        num_layers: Optional[int] = None,
        use_set_head: Optional[bool] = None,
    ) -> "ScryModel":
        """Load a saved Scry v1, v2, or layer-truncated checkpoint (BF16 or packed W4/W8) from disk."""
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        from scry_router.quantization import (
            _truncate_hf_text_config,
            is_quantized_checkpoint_dir,
            load_quantized_checkpoint,
        )

        cdir = Path(ckpt_dir)
        if not (cdir / "scry_config.json").is_file() and (cdir / "final" / "scry_config.json").is_file():
            cdir = cdir / "final"

        if is_quantized_checkpoint_dir(cdir):
            return load_quantized_checkpoint(
                cdir,
                device=device,
                dtype=dtype,
                tokenizer=tokenizer,
                local_files_only=local_files_only,
                num_layers=num_layers,
                use_set_head=use_set_head,
            )

        is_cuda_dev = device is not None and torch.device(str(device)).type == "cuda"
        eff_dtype = dtype if dtype is not None else (torch.bfloat16 if is_cuda_dev else torch.float32)

        with open(cdir / "scry_config.json", "r", encoding="utf-8") as f:
            raw = json.load(f)
        cfg = ScryConfig.from_dict(raw)
        if use_set_head is not None:
            cfg.use_set_head = bool(use_set_head)

        if tokenizer is None:
            tok_path = cdir / "tokenizer" if (cdir / "tokenizer").is_dir() else cfg.model_id
            tokenizer = AutoTokenizer.from_pretrained(
                str(tok_path), trust_remote_code=True, local_files_only=local_files_only
            )
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token

        attn_impl = cfg.attn_implementation
        if cfg.order_mode == "cand_bi_fullattn" and attn_impl == "flash_attention_2":
            attn_impl = "sdpa"

        hf_cfg = AutoConfig.from_pretrained(
            str(cdir / "backbone"), trust_remote_code=True, local_files_only=True
        )
        if num_layers is not None:
            _truncate_hf_text_config(hf_cfg, int(num_layers))

        lm = AutoModelForCausalLM.from_pretrained(
            str(cdir / "backbone"),
            config=hf_cfg,
            dtype=eff_dtype,
            attn_implementation=attn_impl,
            trust_remote_code=True,
            local_files_only=True,
        )
        if hasattr(lm, "lm_head"):
            lm.lm_head = nn.Identity()

        model = cls(lm, tokenizer, cfg)
        heads_state = torch.load(cdir / "scry_heads.pt", map_location="cpu", weights_only=True)
        load_scry_heads_state(model.heads, heads_state, source_desc=str(cdir))

        set_head_p = cdir / "scry_set_head.pt"
        if model.set_head is not None:
            if not set_head_p.is_file():
                raise FileNotFoundError(
                    f"Checkpoint {cdir} has use_set_head=True but 'scry_set_head.pt' is missing. "
                    "Pass use_set_head=False to load in Head-1A-only mode."
                )
            sh_state = torch.load(set_head_p, map_location="cpu", weights_only=True)
            load_set_head_state(model.set_head, sh_state, source_desc=str(cdir))

        model.calibration_profiles = cls._load_calibration_profiles_json(cdir)

        if device is not None:
            model = model.to(device)
        model.eval()
        return model
