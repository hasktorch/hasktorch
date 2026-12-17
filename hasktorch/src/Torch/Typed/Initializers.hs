{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE ConstraintKinds #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE FlexibleContexts #-}
{-# LANGUAGE FlexibleInstances #-}
{-# LANGUAGE KindSignatures #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeOperators #-}

module Torch.Typed.Initializers where

import GHC.TypeLits
import qualified Torch.Functional as D
import Torch.Initializers (FanMode (..), NonLinearity (..), calculateGain, getter)
import qualified Torch.Tensor as D
import Torch.Typed.Auxiliary (natValI)
import Torch.Typed.Factories
import Torch.Typed.Functional (mulScalar, subScalar)
import Torch.Typed.Tensor

class HasFans (shape :: [Nat]) where
  -- | output feature maps, input feature maps and receptive field
  weightShape :: (Int, Int, [Int])

instance
  (KnownNat numOutputFmaps, KnownNat numInputFmaps, KnownShape receptiveField) =>
  HasFans (numOutputFmaps ': numInputFmaps ': receptiveField)
  where
  weightShape = (natValI @numOutputFmaps, natValI @numInputFmaps, shapeVal @receptiveField)

type Initializable shape dtype device =
  ( HasFans shape,
    TensorOptions shape dtype device,
    RandDTypeIsValid device dtype
  )

-- | Fan-in / Fan-out scaling calculation
calculateFan :: forall shape. (HasFans shape) => (Int, Int)
calculateFan = (numInputFmaps * receptiveFieldSize, numOutputFmaps * receptiveFieldSize)
  where
    (numOutputFmaps, numInputFmaps, receptiveField) = weightShape @shape
    receptiveFieldSize = product receptiveField

-- | Xavier Initialization - Uniform
xavierUniform ::
  forall shape dtype device.
  (Initializable shape dtype device) =>
  Float ->
  IO (Tensor device dtype shape)
xavierUniform gain = subScalar bound . mulScalar (bound * 2.0) <$> rand
  where
    (fanIn, fanOut) = calculateFan @shape
    std = gain * sqrt (2.0 / (fromIntegral fanIn + fromIntegral fanOut))
    bound = sqrt 3.0 * std

-- | Xavier Initialization - Normal
xavierNormal ::
  forall shape dtype device.
  (Initializable shape dtype device) =>
  Float ->
  IO (Tensor device dtype shape)
xavierNormal gain = mulScalar std <$> randn
  where
    (fanIn, fanOut) = calculateFan @shape
    std = gain * sqrt (2.0 / (fromIntegral fanIn + fromIntegral fanOut))

-- | Kaiming Initialization - Uniform
kaimingUniform ::
  forall shape dtype device.
  (Initializable shape dtype device) =>
  FanMode ->
  NonLinearity ->
  IO (Tensor device dtype shape)
kaimingUniform mode nonlinearity = subScalar bound . mulScalar (bound * 2.0) <$> rand
  where
    fanValue = fromIntegral $ getter mode (calculateFan @shape)
    std = calculateGain nonlinearity / sqrt fanValue
    bound = sqrt 3.0 * std

-- | Kaiming Initialization - Normal
kaimingNormal ::
  forall shape dtype device.
  (Initializable shape dtype device) =>
  FanMode ->
  NonLinearity ->
  IO (Tensor device dtype shape)
kaimingNormal mode nonlinearity = mulScalar std <$> randn
  where
    fanValue = fromIntegral $ getter mode (calculateFan @shape)
    std = calculateGain nonlinearity / sqrt fanValue

-- | Orthogonal Initialization
-- based on https://github.com/pytorch/pytorch/blob/v2.9.1/torch/nn/init.py#L629
orthogonal ::
  forall shape dtype device.
  (Initializable shape dtype device) =>
  Float ->
  IO (Tensor device dtype shape)
orthogonal gain = mulScalar gain . UnsafeMkTensor . orthogonalize . toDynamic <$> randn @shape @dtype @device
  where
    (rows, numInputFmaps, receptiveField) = weightShape @shape
    cols = numInputFmaps * product receptiveField
    transposeIfWide = if rows < cols then D.transpose2D else id
    orthogonalize init = D.reshape (rows : numInputFmaps : receptiveField) (transposeIfWide q)
      where
        (a, tau) = D.geqrf $ transposeIfWide $ D.reshape [rows, cols] init
        q = D.orgqr a tau * D.sign (D.diag (D.Diag 0) a)

{- PyTorch defaults -}

kaimingUniform' :: forall shape dtype device. (Initializable shape dtype device) => IO (Tensor device dtype shape)
kaimingUniform' = kaimingUniform FanIn (LeakyRelu 0.0)

kaimingNormal' :: forall shape dtype device. (Initializable shape dtype device) => IO (Tensor device dtype shape)
kaimingNormal' = kaimingNormal FanIn (LeakyRelu 0.0)

xavierUniform' :: forall shape dtype device. (Initializable shape dtype device) => IO (Tensor device dtype shape)
xavierUniform' = xavierUniform 1.0

xavierNormal' :: forall shape dtype device. (Initializable shape dtype device) => IO (Tensor device dtype shape)
xavierNormal' = xavierNormal 1.0

orthogonal' :: forall shape dtype device. (Initializable shape dtype device) => IO (Tensor device dtype shape)
orthogonal' = orthogonal 1.0
