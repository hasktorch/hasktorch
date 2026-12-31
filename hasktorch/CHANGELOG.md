# Changelog for hasktorch

## 0.2.2.0

- Add support for Stackage lts-23.24 (GHC 9.8); the previous release used GHC 9.6.
- Add `BFloat16` to `DTypeIsFloatingPoint` and `KnownDType`.
- Implement the AdamW optimizer.
- Expose the parameter group interface for `CppOptim` (per-group Adam/AdamW options).
- Implement non-blocking host-to-device transfer.
- Remove partial signatures from `Torch.Typed.NN.Convolution`.
- Initialize the typed `Linear`, `Conv*d` and `ConvTranspose*d` like PyTorch, uniformly within `1 / sqrt fan_in`, instead of from the standard normal distribution.
