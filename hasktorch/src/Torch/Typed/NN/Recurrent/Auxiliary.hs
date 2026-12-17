{-# LANGUAGE DeriveGeneric #-}

module Torch.Typed.NN.Recurrent.Auxiliary where

import GHC.Generics

data RNNInitialization
  = ConstantInitialization
  | LearnedInitialization
  deriving (Show, Generic)
