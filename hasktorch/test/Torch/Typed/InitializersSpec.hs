{-# LANGUAGE DataKinds #-}

module Torch.Typed.InitializersSpec
  ( Torch.Typed.InitializersSpec.spec,
  )
where

import Test.Hspec (Expectation, Spec, describe, it, shouldBe, shouldSatisfy)
import qualified Torch.DType as D
import qualified Torch.Device as D
import qualified Torch.Functional as F
import Torch.Initializers (FanMode (..), NonLinearity (..))
import Torch.Tensor (asValue, reshape, size)
import Torch.TensorFactories (eye')
import Torch.Typed.AuxiliarySpec (checkDynamicTensorAttributes)
import Torch.Typed.Initializers
import Torch.Typed.Tensor (Tensor, toDynamic)

type CPU = '( 'D.CPU, 0)

stats :: Tensor device 'D.Float shape -> (Float, Float, Float)
stats t = (asValue (F.mean x), asValue (F.std x), asValue (F.max (F.abs x)))
  where
    x = toDynamic t

shouldBeUniformIn :: Tensor device 'D.Float shape -> Float -> Expectation
shouldBeUniformIn t bound =
  stats t
    `shouldSatisfy` ( \(m, s, largest) ->
                        abs m < 0.05 * bound && abs (s - bound / sqrt 3) < 0.05 * bound && largest <= bound * 1.00001
                    )

shouldBeNormalWith :: Tensor device 'D.Float shape -> Float -> Expectation
shouldBeNormalWith t std =
  stats t `shouldSatisfy` (\(m, s, largest) -> abs m < 0.05 * std && abs (s - std) < 0.05 * std && largest > 2 * std)

shouldBeOrthogonalWith :: Tensor device 'D.Float shape -> Float -> Expectation
shouldBeOrthogonalWith t gain =
  F.all (F.isclose 1e-4 1e-4 False gram (F.mulScalar (gain * gain) (eye' n n))) `shouldBe` True
  where
    w = reshape [size 0 (toDynamic t), -1] (toDynamic t)
    n = min (size 0 w) (size 1 w)
    gram = if size 0 w < size 1 w then F.matmul w (F.transpose2D w) else F.matmul (F.transpose2D w) w

spec :: Spec
spec = describe "Check typed initializers" $ do
  it "xavier uniform" $
    (xavierUniform 2 :: IO (Tensor CPU 'D.Float '[300, 200])) >>= (`shouldBeUniformIn` (2 * sqrt (6 / 500)))
  it "xavier normal" $
    (xavierNormal 1 :: IO (Tensor CPU 'D.Float '[300, 200])) >>= (`shouldBeNormalWith` sqrt (2 / 500))
  it "kaiming uniform, fan in" $
    (kaimingUniform FanIn Relu :: IO (Tensor CPU 'D.Float '[300, 200])) >>= (`shouldBeUniformIn` sqrt (6 / 200))
  it "kaiming uniform, fan out" $
    (kaimingUniform FanOut Relu :: IO (Tensor CPU 'D.Float '[300, 200])) >>= (`shouldBeUniformIn` sqrt (6 / 300))
  it "kaiming normal" $
    (kaimingNormal FanIn Tanh :: IO (Tensor CPU 'D.Float '[300, 200])) >>= (`shouldBeNormalWith` ((5 / 3) / sqrt 200))
  it "fans include the receptive field" $
    (kaimingNormal FanIn Relu :: IO (Tensor CPU 'D.Float '[64, 32, 3, 3]))
      >>= (`shouldBeNormalWith` sqrt (2 / (32 * 3 * 3)))
  it "orthogonal, more rows than columns" $
    (orthogonal 1 :: IO (Tensor CPU 'D.Float '[300, 200])) >>= (`shouldBeOrthogonalWith` 1)
  it "orthogonal, more columns than rows" $
    (orthogonal 2 :: IO (Tensor CPU 'D.Float '[64, 32, 3, 3])) >>= (`shouldBeOrthogonalWith` 2)
  it "shape, dtype and device follow the type" $
    ((xavierUniform 1 :: IO (Tensor CPU 'D.Double '[7, 5])) >>= checkDynamicTensorAttributes)
      >> ((orthogonal 1 :: IO (Tensor CPU 'D.Double '[7, 5])) >>= checkDynamicTensorAttributes)
      >> ((orthogonal 1 :: IO (Tensor CPU 'D.Double '[5, 7, 3])) >>= checkDynamicTensorAttributes)
