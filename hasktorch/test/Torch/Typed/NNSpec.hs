{-# LANGUAGE DataKinds #-}
{-# LANGUAGE TypeApplications #-}

module Torch.Typed.NNSpec
  ( Torch.Typed.NNSpec.spec,
  )
where

import Test.Hspec
import qualified Torch.Functional as D
import qualified Torch.Tensor as D
import Torch.Typed

spec :: Spec
spec = describe "default initialization" $ do
  -- uniform within one over the square root of the fan-in, as in PyTorch
  it "Linear" $ do
    Linear w b <- sample (LinearSpec @100 @50 @'Float @'( 'CPU, 0))
    checkBound 100 (toDynamic . toDependent $ w) (toDynamic . toDependent $ b)
  it "Conv1d" $ do
    Conv1d w b <- sample (Conv1dSpec @8 @40 @5 @'Float @'( 'CPU, 0))
    checkBound (8 * 5) (toDynamic . toDependent $ w) (toDynamic . toDependent $ b)
  it "Conv2d" $ do
    Conv2d w b <- sample (Conv2dSpec @8 @40 @3 @2 @'Float @'( 'CPU, 0))
    checkBound (8 * 3 * 2) (toDynamic . toDependent $ w) (toDynamic . toDependent $ b)
  it "Conv3d" $ do
    Conv3d w b <- sample (Conv3dSpec @8 @40 @3 @2 @1 @'Float @'( 'CPU, 0))
    checkBound (8 * 3 * 2 * 1) (toDynamic . toDependent $ w) (toDynamic . toDependent $ b)
  it "ConvTranspose1d" $ do
    ConvTranspose1d w b <- sample (ConvTranspose1dSpec @8 @40 @5 @'Float @'( 'CPU, 0))
    checkBound (40 * 5) (toDynamic . toDependent $ w) (toDynamic . toDependent $ b)
  it "ConvTranspose2d" $ do
    ConvTranspose2d w b <- sample (ConvTranspose2dSpec @8 @40 @3 @2 @'Float @'( 'CPU, 0))
    checkBound (40 * 3 * 2) (toDynamic . toDependent $ w) (toDynamic . toDependent $ b)
  it "ConvTranspose3d" $ do
    ConvTranspose3d w b <- sample (ConvTranspose3dSpec @8 @40 @3 @2 @1 @'Float @'( 'CPU, 0))
    checkBound (40 * 3 * 2 * 1) (toDynamic . toDependent $ w) (toDynamic . toDependent $ b)
  where
    checkBound :: Float -> D.Tensor -> D.Tensor -> Expectation
    checkBound fanIn w b = do
      let bound = 1 / Prelude.sqrt fanIn
          largest t = D.asValue (D.max (D.abs t)) / bound :: Float
      -- at least 1600 weights and 40 biases, so the largest is close to the bound
      largest w `shouldSatisfy` (\x -> x > 0.95 && x <= 1.0001)
      largest b `shouldSatisfy` (\x -> x > 0.6 && x <= 1.0001)

testLinear ::
  IO
    ( HList
        '[ Parameter '( 'CPU, 0) 'Float '[5, 10],
           Parameter '( 'CPU, 0) 'Float '[5]
         ]
    )
testLinear = do
  let spec = LinearSpec @10 @5 @'Float @'( 'CPU, 0)
  model <- sample spec
  pure . flattenParameters $ model

testDropout :: IO (HList '[])
testDropout = do
  let spec = DropoutSpec 0.1
  model <- sample spec
  pure . flattenParameters $ model

testConstEmbedding :: IO (HList '[])
testConstEmbedding = do
  let spec = ConstEmbeddingSpec @'Nothing @10 @8 @'Float @'( 'CPU, 0) zeros
  model <- sample spec
  pure . flattenParameters $ model

testLearnedEmbeddingWithRandomInit :: IO (HList '[Parameter '( 'CPU, 0) 'Float '[10, 8]])
testLearnedEmbeddingWithRandomInit = do
  let spec = LearnedEmbeddingWithRandomInitSpec @'Nothing @10 @8 @'Float @'( 'CPU, 0)
  model <- sample spec
  pure . flattenParameters $ model

testLearnedEmbeddingWithCustomInit :: IO (HList '[Parameter '( 'CPU, 0) 'Float '[10, 8]])
testLearnedEmbeddingWithCustomInit = do
  let spec = LearnedEmbeddingWithCustomInitSpec @'Nothing @10 @8 @'Float @'( 'CPU, 0) zeros
  model <- sample spec
  pure . flattenParameters $ model

testConv1d ::
  IO
    ( HList
        '[ Parameter '( 'CPU, 0) 'Float '[5, 10, 3],
           Parameter '( 'CPU, 0) 'Float '[5]
         ]
    )
testConv1d = do
  let spec = Conv1dSpec @10 @5 @3 @'Float @'( 'CPU, 0)
  model <- sample spec
  pure . flattenParameters $ model

testConv2d ::
  IO
    ( HList
        '[ Parameter '( 'CPU, 0) 'Float '[5, 10, 3, 2],
           Parameter '( 'CPU, 0) 'Float '[5]
         ]
    )
testConv2d = do
  let spec = Conv2dSpec @10 @5 @3 @2 @'Float @'( 'CPU, 0)
  model <- sample spec
  pure . flattenParameters $ model

testConv3d ::
  IO
    ( HList
        '[ Parameter '( 'CPU, 0) 'Float '[5, 10, 3, 2, 1],
           Parameter '( 'CPU, 0) 'Float '[5]
         ]
    )
testConv3d = do
  let spec = Conv3dSpec @10 @5 @3 @2 @1 @'Float @'( 'CPU, 0)
  model <- sample spec
  pure . flattenParameters $ model

testLayerNorm ::
  IO
    ( HList
        '[ Parameter '( 'CPU, 0) 'Float '[5],
           Parameter '( 'CPU, 0) 'Float '[5]
         ]
    )
testLayerNorm = do
  let spec = LayerNormSpec @'[5] @'Float @'( 'CPU, 0) 0.1
  model <- sample spec
  pure . flattenParameters $ model
