{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE FlexibleContexts #-}
{-# LANGUAGE KindSignatures #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}

module Torch.Typed.NN.Initialization where

import GHC.TypeLits
import Torch.Typed.Factories
import Torch.Typed.Functional (mulScalar, subScalar)
import Torch.Typed.Tensor

-- | Sample a parameter of a linear or convolution layer the way PyTorch does by
-- default: uniformly from @[-bound, bound)@, where @bound@ is one over the square
-- root of the fan-in of the layer. Weight and bias have the same bound.
--
-- The fan-in is the product of all dimensions of the weight but the first.
sampleWithFanInOf ::
  forall (weightShape :: [Nat]) shape dtype device.
  ( KnownShape weightShape,
    TensorOptions shape dtype device,
    RandDTypeIsValid device dtype
  ) =>
  IO (Tensor device dtype shape)
sampleWithFanInOf = subScalar bound . mulScalar (2 * bound) <$> rand
  where
    fanIn = product . drop 1 $ shapeVal @weightShape
    bound = if fanIn > 0 then 1 / sqrt (fromIntegral fanIn) else 0 :: Float
