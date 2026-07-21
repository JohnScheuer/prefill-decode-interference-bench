MODELS = [
    "Qwen/Qwen2-0.5B-Instruct",
    "Qwen/Qwen2-1.5B-Instruct",
]

PROMPT_LENGTHS = [128, 256, 512]
DECODE_BATCH_SIZES = [1, 4]
DECODE_STEPS = 32
DECODE_CONTEXT_LEN = 128

MAX_EXAMPLES = 3
TIMING_RUNS = 2

DEVICE = "cuda"
DTYPE = "float16"

_FIN = (
    "The Federal Reserve raised interest rates by 25 basis points on Wednesday "
    "citing persistent inflation and a resilient labor market. Officials signaled "
    "that further increases may be necessary if price pressures do not subside. "
    "Markets responded with a sharp decline in equity prices as investors adjusted "
    "their expectations for future monetary policy. Bond yields rose sharply across "
    "the curve with the two-year Treasury note reaching its highest level in fifteen years. "
    "The central bank revised its projections for economic growth downward while maintaining "
    "that a soft landing remains achievable. Consumer spending has remained robust despite "
    "elevated borrowing costs with retail sales beating expectations for the third consecutive "
    "month. The labor market continues to add jobs at a pace that exceeds what economists "
    "consider consistent with price stability. Corporate earnings have held up better than "
    "anticipated although profit margins are compressing as input costs remain elevated. "
)

_ML = (
    "Transformer architectures rely on the self-attention mechanism to model long-range "
    "dependencies between tokens in a sequence. The attention matrix has quadratic complexity "
    "with respect to sequence length which poses significant memory and compute challenges "
    "for long-context inference. Several approaches have been proposed to mitigate this "
    "including sparse attention patterns linear approximations and sliding window mechanisms. "
    "Flash attention reformulates the attention computation to minimize memory bandwidth usage "
    "by tiling the operation across SRAM rather than materializing the full attention matrix "
    "in high bandwidth memory. This approach achieves significant speedups particularly for "
    "long sequences where memory bandwidth rather than compute becomes the bottleneck. "
    "Speculative decoding reduces latency by using a smaller draft model to propose multiple "
    "tokens which the larger target model then verifies in parallel. Continuous batching "
    "improves GPU utilization by allowing new requests to join a batch as sequence slots become "
    "available rather than waiting for all sequences in a batch to complete. "
)

_LIT = (
    "She had not expected to find the letter still on the doorstep half-soaked from the "
    "morning rain. The handwriting was unmistakably his angular hurried the kind of script "
    "that suggested a man who thought faster than he could write. She stood in the doorway "
    "for a long moment before bending to pick it up already knowing that whatever it contained "
    "would change the remainder of her afternoon and possibly the remainder of her life. "
    "The envelope was heavier than it should have been for a single sheet of paper. "
    "She brought it inside and set it on the kitchen table without opening it and filled "
    "the kettle and stood watching the blue flame beneath it with the particular quality of "
    "attention one gives to things that do not require attention when one is avoiding something "
    "that does. "
)

_SCI = (
    "Neural scaling laws describe the empirical relationship between model performance and the "
    "amount of compute data and parameters used during training. Research has demonstrated that "
    "loss decreases as a power law with respect to each of these quantities when the others are "
    "held fixed. This has motivated the development of ever larger language models and has led "
    "to the formulation of optimal compute allocation strategies that balance model size against "
    "the number of training tokens for a given compute budget. "
)

EVAL_TEXTS = [
    _FIN + _ML + _SCI + _LIT,
    _ML + _LIT + _FIN + _SCI,
    _LIT + _SCI + _ML + _FIN,
    _SCI + _FIN + _LIT + _ML,
]
