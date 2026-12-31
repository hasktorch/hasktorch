{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE FlexibleContexts #-}
{-# LANGUAGE FlexibleInstances #-}
{-# LANGUAGE KindSignatures #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeOperators #-}

module Torch.Typed.NN.Initialization where

import GHC.TypeLits
import Torch.Typed.Auxiliary (natValI)
import Torch.Typed.Factories
import Torch.Typed.Functional (mulScalar, subScalar)
import Torch.Typed.Tensor

-- | Shapes of weights that have a fan-in. As in PyTorch, those with fewer than two
-- dimensions have none, and are rejected by the type checker.
class HasFanIn (weightShape :: [Nat]) where
  -- | The product of all dimensions but the first.
  fanInOf :: Int

instance
  (KnownNat numInputFmaps, KnownShape receptiveField) =>
  HasFanIn (numOutputFmaps ': numInputFmaps ': receptiveField)
  where
  fanInOf = natValI @numInputFmaps * product (shapeVal @receptiveField)

-- | Sample a parameter of a linear or convolution layer the way PyTorch does by
-- default: uniformly from @[-bound, bound)@, where @bound@ is one over the square
-- root of the fan-in of the layer. Weight and bias have the same bound.
sampleWithFanInOf ::
  forall (weightShape :: [Nat]) shape dtype device.
  ( HasFanIn weightShape,
    TensorOptions shape dtype device,
    RandDTypeIsValid device dtype
  ) =>
  IO (Tensor device dtype shape)
sampleWithFanInOf = subScalar bound . mulScalar (2 * bound) <$> rand
  where
    fanIn = fanInOf @weightShape
    bound = if fanIn > 0 then 1 / sqrt (fromIntegral fanIn) else 0 :: Float
