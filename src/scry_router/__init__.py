"""scry-router: Self-contained production zero-decode prefill router for Scry v2 & v2.1."""

from scry_router.calibration import (
    clopper_pearson_lower_bound,
    fit_oof_head2_platt_clopper_pearson,
    regularized_incomplete_beta,
)
from scry_router.config import (
    BUILTIN_V21_CALIBRATION_PROFILES,
    SENTINEL_ID_LIST,
    SENTINEL_IDS,
    SENTINEL_NAMES,
    VALID_CALIBRATION_PROFILES,
    VALID_OPERATING_POINTS,
    VALID_ORDER_MODES,
    VALID_QUANTIZATIONS,
    VALID_ROUTER_MODES,
    VALID_SELECTION_POLICIES,
    VALID_SET_DECODE_UTILITIES,
    ResolvedCalibrationProfile,
    ScryConfig,
    resolve_calibration_profile,
)
from scry_router.ensemble import ScryEnsemble, generate_deterministic_permutations
from scry_router.model import ScryModel
from scry_router.quantization import (
    QUANT_FORMAT_VERSION,
    PackedInt4Embedding,
    PackedInt4Linear,
    PackedInt8Linear,
    compute_module_storage_bytes,
    load_quantized_checkpoint,
)
from scry_router.registry import (
    MODEL_REGISTRY,
    ModelSpec,
    download_model,
    get_model_spec,
    list_models,
    register_model,
    resolve_checkpoint_path,
)
from scry_router.retrieval import (
    BM25Index,
    MultiHopRetriever,
    RetrieverProtocol,
    SearchResult,
    SearchRoundTrace,
)
from scry_router.router import RouteResult, ScryRouter, compute_bayes_prior_prob

__version__ = "2.0.0"

__all__ = [
    "__version__",
    # Primary SDK
    "ScryRouter",
    "RouteResult",
    "ScryEnsemble",
    "ScryModel",
    "ScryConfig",
    # Registry & downloads (v2 & v2.1)
    "ModelSpec",
    "MODEL_REGISTRY",
    "list_models",
    "get_model_spec",
    "register_model",
    "download_model",
    "resolve_checkpoint_path",
    # Multi-round retrieval
    "BM25Index",
    "RetrieverProtocol",
    "MultiHopRetriever",
    "SearchResult",
    "SearchRoundTrace",
    # Packed W4/W8 runtime loader
    "QUANT_FORMAT_VERSION",
    "PackedInt4Linear",
    "PackedInt8Linear",
    "PackedInt4Embedding",
    "load_quantized_checkpoint",
    "compute_module_storage_bytes",
    # Calibration & statistics
    "ResolvedCalibrationProfile",
    "BUILTIN_V21_CALIBRATION_PROFILES",
    "resolve_calibration_profile",
    "regularized_incomplete_beta",
    "clopper_pearson_lower_bound",
    "fit_oof_head2_platt_clopper_pearson",
    # Utilities & constants
    "compute_bayes_prior_prob",
    "generate_deterministic_permutations",
    "SENTINEL_NAMES",
    "SENTINEL_IDS",
    "SENTINEL_ID_LIST",
    "VALID_ORDER_MODES",
    "VALID_ROUTER_MODES",
    "VALID_QUANTIZATIONS",
    "VALID_OPERATING_POINTS",
    "VALID_SELECTION_POLICIES",
    "VALID_CALIBRATION_PROFILES",
    "VALID_SET_DECODE_UTILITIES",
]
