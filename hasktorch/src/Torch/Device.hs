{-# LANGUAGE FlexibleInstances #-}
{-# LANGUAGE MultiParamTypeClasses #-}

module Torch.Device where

import qualified Data.Int as I
import Torch.Internal.Class (Castable (..))
import qualified Torch.Internal.Const as ATen
import qualified Torch.Internal.Type as ATen

-- | The kind of a device.
--
-- 'PrivateUse1' is the slot that libtorch reserves for backends that live
-- outside of its source tree. It is usable once such a backend has been loaded
-- into the process and has registered itself.
data DeviceType = CPU | CUDA | MPS | PrivateUse1
  deriving (Eq, Ord, Show)

data Device = Device {deviceType :: DeviceType, deviceIndex :: I.Int16}
  deriving (Eq, Ord, Show)

instance Castable DeviceType ATen.DeviceType where
  cast CPU f = f ATen.kCPU
  cast CUDA f = f ATen.kCUDA
  cast MPS f = f ATen.kMPS
  cast PrivateUse1 f = f ATen.kPrivateUse1

  uncast x f
    | x == ATen.kCPU = f CPU
    | x == ATen.kCUDA = f CUDA
    | x == ATen.kMPS = f MPS
    | x == ATen.kPrivateUse1 = f PrivateUse1
