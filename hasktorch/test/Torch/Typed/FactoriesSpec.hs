{-# LANGUAGE DataKinds #-}
{-# LANGUAGE FlexibleContexts #-}
{-# LANGUAGE FlexibleInstances #-}
{-# LANGUAGE GADTs #-}
{-# LANGUAGE MultiParamTypeClasses #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeOperators #-}
{-# LANGUAGE UndecidableInstances #-}

module Torch.Typed.FactoriesSpec
  ( Torch.Typed.FactoriesSpec.spec,
  )
where

import Data.Proxy
import GHC.TypeLits
import Test.Hspec (Spec, describe, it, shouldBe)
import Test.QuickCheck ()
import qualified Torch.Tensor as D
import Torch.Typed
import Torch.Typed.AuxiliarySpec

data SimpleFactoriesSpec = ZerosSpec | OnesSpec | FullSpec

instance
  ( TensorOptions shape dtype device
  ) =>
  Apply' SimpleFactoriesSpec ((Proxy device, (Proxy dtype, Proxy shape)), IO ()) (IO ())
  where
  apply' ZerosSpec (_, agg) =
    agg >> do
      let t = zeros :: Tensor device dtype shape
      checkDynamicTensorAttributes t
  apply' OnesSpec (_, agg) =
    agg >> do
      let t = ones :: Tensor device dtype shape
      checkDynamicTensorAttributes t
  apply' FullSpec (_, agg) =
    agg >> do
      let t = full (2.0 :: Float) :: Tensor device dtype shape
      checkDynamicTensorAttributes t

data RandomFactoriesSpec = RandSpec | RandnSpec

instance
  ( TensorOptions shape dtype device,
    RandDTypeIsValid device dtype
  ) =>
  Apply' RandomFactoriesSpec ((Proxy device, (Proxy dtype, Proxy shape)), IO ()) (IO ())
  where
  apply' RandSpec (_, agg) =
    agg >> do
      t <- rand :: IO (Tensor device dtype shape)
      checkDynamicTensorAttributes t
  apply' RandnSpec (_, agg) =
    agg >> do
      t <- randn :: IO (Tensor device dtype shape)
      checkDynamicTensorAttributes t

data ArangeSpec = ArangeSpec

instance
  ( KnownNat start,
    KnownNat end,
    KnownNat step,
    start <= end,
    1 <= step,
    len ~ ArangeLength start end step,
    TensorOptions '[len] dtype device,
    DTypeIsNotBool device dtype,
    DTypeIsNotComplex device dtype
  ) =>
  Apply' ArangeSpec ((Proxy device, (Proxy dtype, (Proxy start, Proxy end, Proxy step))), IO ()) (IO ())
  where
  apply' ArangeSpec (_, agg) =
    agg >> do
      let t = arange @start @end @step :: Tensor device dtype '[len]
      checkDynamicTensorAttributes t
      D.asValue (D.toType Int64 (toDynamic (toCPU t)))
        `shouldBe` [natValI @start, natValI @start + natValI @step .. natValI @end - 1]

data ArangeNaturalsSpec = ArangeNaturalsSpec

instance
  ( KnownNat n,
    TensorOptions '[n] dtype device,
    DTypeIsNotBool device dtype,
    DTypeIsNotComplex device dtype
  ) =>
  Apply' ArangeNaturalsSpec ((Proxy device, (Proxy dtype, Proxy n)), IO ()) (IO ())
  where
  apply' ArangeNaturalsSpec (_, agg) =
    agg >> do
      let t = arangeNaturals :: Tensor device dtype '[n]
      checkDynamicTensorAttributes t
      D.asValue (D.toType Int64 (toDynamic (toCPU t))) `shouldBe` [0 .. natValI @n - 1]

spec :: Spec
spec = foldMap spec' availableDevices

spec' :: Device -> Spec
spec' device =
  describe ("for " <> show device) $ do
    let standardShapes = Proxy @'[2, 3] :. HNil -- (Proxy :: Proxy ('[] :: [Nat])) :. Proxy @'[0]  :. Proxy @'[0, 1] :. Proxy @'[1, 0] :. Proxy @'[2, 3] :. HNil
    describe "simple factories" $ do
      let dispatch simpleFactoriesSpec =
            case device of
              Device {deviceType = CPU, deviceIndex = 0} ->
                hfoldrM @IO simpleFactoriesSpec () (hattach cpu (hproduct allDTypes standardShapes))
              Device {deviceType = CUDA, deviceIndex = 0} ->
                hfoldrM @IO simpleFactoriesSpec () (hattach cuda0 (hproduct allDTypes standardShapes))
              Device {deviceType = MPS, deviceIndex = 0} ->
                hfoldrM @IO simpleFactoriesSpec () (hattach mps (hproduct mpsDTypes standardShapes))
      it "ones" $ dispatch ZerosSpec
      it "zeros" $ dispatch OnesSpec
      it "full" $ dispatch FullSpec
    describe "random factories" $ do
      let dispatch randomFactoriesSpec =
            case device of
              Device {deviceType = CPU, deviceIndex = 0} ->
                hfoldrM @IO randomFactoriesSpec () (hattach cpu (hproduct standardFloatingPointDTypes standardShapes))
              Device {deviceType = CUDA, deviceIndex = 0} ->
                hfoldrM @IO randomFactoriesSpec () (hattach cuda0 (hproduct allFloatingPointDTypes standardShapes))
              Device {deviceType = MPS, deviceIndex = 0} ->
                hfoldrM @IO randomFactoriesSpec () (hattach mps (hproduct mpsFloatingPointDTypes standardShapes))
      it "rand" $ dispatch RandSpec
      it "randn" $ dispatch RandnSpec
    describe "advanced factories" $ do
      it "arange" $ do
        let bounds =
              hzip3
                (Proxy @0 :. Proxy @2 :. Proxy @3 :. Proxy @4 :. HNil)
                (Proxy @10 :. Proxy @10 :. Proxy @4 :. Proxy @4 :. HNil)
                (Proxy @5 :. Proxy @3 :. Proxy @7 :. Proxy @1 :. HNil)
        case device of
          Device {deviceType = CPU, deviceIndex = 0} ->
            hfoldrM @IO ArangeSpec () (hattach cpu (hproduct (withHalf standardDTypes) bounds))
          Device {deviceType = CUDA, deviceIndex = 0} ->
            hfoldrM @IO ArangeSpec () (hattach cuda0 (hproduct (withHalf standardDTypes) bounds))
          Device {deviceType = MPS, deviceIndex = 0} ->
            hfoldrM @IO ArangeSpec () (hattach mps (hproduct mpsDTypes bounds))
      it "arangeNaturals" $ do
        let sizes = Proxy @0 :. Proxy @1 :. Proxy @4 :. HNil
        case device of
          Device {deviceType = CPU, deviceIndex = 0} ->
            hfoldrM @IO ArangeNaturalsSpec () (hattach cpu (hproduct (withHalf standardDTypes) sizes))
          Device {deviceType = CUDA, deviceIndex = 0} ->
            hfoldrM @IO ArangeNaturalsSpec () (hattach cuda0 (hproduct (withHalf standardDTypes) sizes))
          Device {deviceType = MPS, deviceIndex = 0} ->
            hfoldrM @IO ArangeNaturalsSpec () (hattach mps (hproduct mpsDTypes sizes))
      it "linspace" $ case device of
        Device {deviceType = CPU, deviceIndex = 0} -> do
          let t = linspace @3 @'( 'CPU, 0) (1 :: Int) (3 :: Int)
          checkDynamicTensorAttributes t
        Device {deviceType = CUDA, deviceIndex = 0} -> do
          let t = linspace @3 @'( 'CUDA, 0) (1 :: Int) (3 :: Int)
          checkDynamicTensorAttributes t
        Device {deviceType = MPS, deviceIndex = 0} -> do
          let t = linspace @3 @'( 'MPS, 0) (1 :: Int) (3 :: Int)
          checkDynamicTensorAttributes t
      it "eyeSquare" $ case device of
        Device {deviceType = CPU, deviceIndex = 0} -> do
          let t = eyeSquare @10 @'Float @'( 'CPU, 0)
          checkDynamicTensorAttributes t
        Device {deviceType = CUDA, deviceIndex = 0} -> do
          let t = eyeSquare @10 @'Float @'( 'CUDA, 0)
          checkDynamicTensorAttributes t
        Device {deviceType = MPS, deviceIndex = 0} -> do
          let t = eyeSquare @10 @'Float @'( 'MPS, 0)
          checkDynamicTensorAttributes t
