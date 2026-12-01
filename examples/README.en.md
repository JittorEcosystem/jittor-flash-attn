# Examples

`attention.py` resolves the official API through `jittor_flash_attn.install()`,
runs one causal forward and backward, and prints shapes, dtypes and the maximum
absolute difference against Jittor's own causal
`scaled_dot_product_attention`.

```bash
jittor-flash-attn setup --source /path/to/flash-attention   # or simply `jittor-flash-attn setup`
python examples/attention.py
```

It needs an sm80+ GPU and the pinned upstream source tree; without CUDA it says
so and exits rather than silently falling back to the SDPA path.
