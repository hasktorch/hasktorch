module DeviceSpec (spec) where

import Control.Exception (evaluate)
import Test.Hspec
import Torch.Device
import Torch.Internal.Cast (cast0)
import qualified Torch.Internal.Class as ATen
import qualified Torch.Internal.Const as ATen
import Torch.Internal.Managed.Type.Context (hasPrivateUse1)
import Torch.Tensor
import Torch.TensorFactories
import Torch.TensorOptions

spec :: Spec
spec = describe "PrivateUse1" $ do
  let privateUse1 = Device PrivateUse1 0
      -- No backend is registered in the test suite, unless someone links one.
      withoutBackend act = do
        registered <- cast0 hasPrivateUse1 :: IO Bool
        if registered then pendingWith "a PrivateUse1 backend is registered" else act
  it "is translated to and from libtorch's device type" $ do
    ATen.cast PrivateUse1 pure `shouldReturn` ATen.kPrivateUse1
    ATen.uncast ATen.kPrivateUse1 pure `shouldReturn` PrivateUse1
  it "is not taken for the device of a CPU tensor" $
    device (toCPU (ones' [2])) `shouldBe` Device CPU 0
  it "refuses to move a tensor when no backend is registered" $
    withoutBackend $
      evaluate (toDevice privateUse1 (ones' [2])) `shouldThrow` errorCall "cannot move tensor from \"CPU:0\" to \"PrivateUse1:0\""
  it "refuses to create a tensor when no backend is registered" $
    withoutBackend $
      evaluate (ones [2] (withDevice privateUse1 defaultOpts)) `shouldThrow` errorCall "cannot move tensor to \"PrivateUse1:0\""
