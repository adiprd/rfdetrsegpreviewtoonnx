# ------------------------------------------------------------------------
# MIT License
# Copyright (c) 2025 PierreMarieCurie
#
# Portions of this file use RF-DETR
# Copyright (c) Roboflow
# Licensed under the Apache License, Version 2.0
# See https://www.apache.org/licenses/LICENSE-2.0 for details.
# ------------------------------------------------------------------------

import argparse
import torch
from pathlib import Path
from typing import Optional
from rfdetr.detr import (
    RFDETRBase,
    RFDETRLarge,
    RFDETRSmall,
    RFDETRNano,
    RFDETRMedium,
    RFDETRSegPreview
)
import onnx
from onnxsim import simplify
import warnings
warnings.filterwarnings('ignore')

def load_rfdetr_model(cpkt: str):
    try:
        # Load checkpoint
        print(f"Loading checkpoint: {cpkt}...")
        obj = torch.load(cpkt, weights_only=False)
        args = obj.get("args", None)
        
        # Debug: Print informasi checkpoint
        print(f"Checkpoint keys: {list(obj.keys())}")
        if args:
            print(f"Args attributes: {[attr for attr in dir(args) if not attr.startswith('_')]}")
            if hasattr(args, 'resolution'):
                print(f"Resolution: {args.resolution}")
            if hasattr(args, 'hidden_dim'):
                print(f"Hidden dim: {args.hidden_dim}")
        
        # Cek terlebih dahulu apakah ini model segmentation
        if "model" in obj:
            print(f"Model state dict length: {len(obj['model'])}")
            # Untuk segmentation model, gunakan RFDETRSegPreview langsung
            print("Loading RF-DETR Seg Preview model")
            model = RFDETRSegPreview(pretrain_weights=cpkt)
            
            # Set resolution manual jika diperlukan
            if hasattr(model.model_config, 'resolution'):
                print(f"Model resolution from config: {model.model_config.resolution}")
            return model
        
        # Object detection model dengan resolusi 432
        elif args and hasattr(args, "resolution") and hasattr(args, "hidden_dim"):
            resolution = args.resolution
            hidden_dim = args.hidden_dim
            
            print(f"Loading model with resolution: {resolution}, hidden_dim: {hidden_dim}")
            
            if resolution == 384:
                print("Assuming the checkpoint corresponds to RF-DETR Nano")
                return RFDETRNano(pretrain_weights=cpkt)
            elif resolution == 432:  # SUPPORT RESOLUSI 432
                print("Loading RF-DETR with resolution 432")
                if hidden_dim == 256:
                    print("Using RF-DETR Base architecture")
                    return RFDETRBase(pretrain_weights=cpkt)
                elif hidden_dim == 384:
                    print("Using RF-DETR Large architecture") 
                    return RFDETRLarge(pretrain_weights=cpkt)
                else:
                    print(f"Using RF-DETR Base as fallback for hidden_dim {hidden_dim}")
                    return RFDETRBase(pretrain_weights=cpkt)
            elif resolution == 512:
                print("Assuming the checkpoint corresponds to RF-DETR Small")
                return RFDETRSmall(pretrain_weights=cpkt)
            elif resolution == 576:
                print("Assuming the checkpoint corresponds to RF-DETR Medium")
                return RFDETRMedium(pretrain_weights=cpkt)
            elif resolution == 560:
                if hidden_dim == 256:
                    print("Assuming the checkpoint corresponds to RF-DETR Base")
                    return RFDETRBase(pretrain_weights=cpkt)
                elif hidden_dim == 384:
                    print("Assuming the checkpoint corresponds to RF-DETR Large")
                    return RFDETRLarge(pretrain_weights=cpkt)
                else:
                    raise ValueError(f"Unknown hidden_dim: {hidden_dim}")
            else:
                # Fallback untuk resolusi lain
                print(f"Unknown resolution {resolution}, using RF-DETR Base as fallback")
                return RFDETRBase(pretrain_weights=cpkt)
        
        else:
            # Jika tidak ada args yang jelas, coba load sebagai segmentation model
            print("No specific architecture detected, trying RF-DETR Seg Preview")
            return RFDETRSegPreview(pretrain_weights=cpkt)
            
    except Exception as e:
        print(f"Error details: {str(e)}")
        raise RuntimeError(f"Error loading RF-DETR model from checkpoint '{cpkt}'") from e

def export_onnx_advanced(checkpoint: str, onnx_name: Optional[str] = None, no_simplify: bool = False) -> None:
    """
    Export RF-DETR model to ONNX dengan handling dynamic operations.
    """
    try:
        # Validate inputs
        if not isinstance(checkpoint, str):
            raise TypeError(f"Expected 'checkpoint' to be a str, got {type(checkpoint).__name__}")
        path = Path(checkpoint)
        if path.suffix not in {".pt", ".pth"}:
            raise ValueError(f"Invalid model file: {checkpoint}. Expected a .pt or .pth file.")
        if onnx_name is None:
            onnx_name = path.with_suffix(".onnx").name

        # Load RF-DETR model
        print("Loading model...")
        rfdetr_model = load_rfdetr_model(checkpoint)
        model = rfdetr_model.model.model
        config = rfdetr_model.model_config

        # Set resolution
        if hasattr(config, 'resolution'):
            resolution = config.resolution
        else:
            resolution = 432  # Default untuk model 432
            print(f"Using default resolution: {resolution}")

        device = config.device
        print(f"Using device: {device}")
        print(f"Input resolution: {resolution}")

        # Prepare dummy input
        batch_size = 1
        dummy_input = torch.randn(batch_size, 3, resolution, resolution, device=device)
        
        # Set model to eval mode
        model.eval()
        
        # Export dengan berbagai approach
        print(f"Exporting model to ONNX: {onnx_name}...")
        
        # Approach 1: Coba export dengan dynamic axes dan opset yang lebih tinggi
        try:
            # Untuk model segmentation, pastikan export mode diatur
            if hasattr(model, 'export'):
                model.export()
            
            # Export dengan dynamic axes
            dynamic_axes = {
                'input': {0: 'batch_size', 2: 'height', 3: 'width'},
                'pred_boxes': {0: 'batch_size', 1: 'num_detections'},
                'pred_logits': {0: 'batch_size', 1: 'num_detections'},
            }
            
            # Tambahkan pred_masks untuk segmentation
            if hasattr(rfdetr_model, 'segmentation_head') or hasattr(model, 'segmentation_head'):
                dynamic_axes['pred_masks'] = {0: 'batch_size', 1: 'num_detections', 2: 'mask_height', 3: 'mask_width'}
            
            torch.onnx.export(
                model,
                dummy_input,
                onnx_name,
                export_params=True,
                opset_version=17,  # Coba opset yang lebih tinggi
                do_constant_folding=True,
                input_names=["input"],
                output_names=["pred_boxes", "pred_logits", "pred_masks"] if hasattr(rfdetr_model, 'segmentation_head') else ["pred_boxes", "pred_logits"],
                dynamic_axes=dynamic_axes,
                verbose=False
            )
            print("Export successful with dynamic axes!")
            
        except Exception as e1:
            print(f"Dynamic axes approach failed: {e1}")
            print("Trying static export...")
            
            # Approach 2: Static export
            try:
                torch.onnx.export(
                    model,
                    dummy_input,
                    onnx_name,
                    export_params=True,
                    opset_version=17,
                    do_constant_folding=True,
                    input_names=["input"],
                    output_names=["pred_boxes", "pred_logits", "pred_masks"] if hasattr(rfdetr_model, 'segmentation_head') else ["pred_boxes", "pred_logits"],
                    verbose=False
                )
                print("Export successful with static axes!")
                
            except Exception as e2:
                print(f"Static export failed: {e2}")
                print("Trying with training=False...")
                
                # Approach 3: Export dengan training=False
                try:
                    with torch.no_grad():
                        torch.onnx.export(
                            model,
                            dummy_input,
                            onnx_name,
                            export_params=True,
                            opset_version=17,
                            do_constant_folding=True,
                            input_names=["input"],
                            output_names=["pred_boxes", "pred_logits", "pred_masks"] if hasattr(rfdetr_model, 'segmentation_head') else ["pred_boxes", "pred_logits"],
                            training=torch.onnx.TrainingMode.EVAL,
                            verbose=False
                        )
                    print("Export successful with training=False!")
                    
                except Exception as e3:
                    print(f"All export approaches failed: {e3}")
                    raise
        
        # Simplify ONNX model
        if not no_simplify:
            try:
                print("Simplifying ONNX model...")
                onnx_model = onnx.load(onnx_name)
                model_simplified, check = simplify(onnx_model)
                if check:
                    onnx.save(model_simplified, onnx_name)
                    print("ONNX model simplified successfully")
                else:
                    print("Warning: ONNX simplification check failed, using original model")
            except Exception as e:
                print(f"Simplification failed: {e}, using original ONNX model")
        
        print(f"Model successfully exported to {onnx_name}")
        
        # Verify the exported model
        try:
            onnx_model = onnx.load(onnx_name)
            onnx.checker.check_model(onnx_model)
            print("ONNX model check passed!")
        except Exception as e:
            print(f"ONNX model check warning: {e}")

    except Exception as e:
        print(f"Export error: {str(e)}")
        raise RuntimeError(f"Failed to export model from checkpoint '{checkpoint}'") from e

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Export RF-DETR model to ONNX format"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to a custom RF-DETR checkpoint (.pth for object detection, .pt for instance segmentation)",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Name of the output ONNX model file. If not provided, checkpoint name will be used with .onnx extension",
    )
    parser.add_argument(
        "--no-simplify",
        action="store_true",
        help="Do not simplify the ONNX model (disabled by default)",
    )
    args = parser.parse_args()

    export_onnx_advanced(args.checkpoint, args.model_name, args.no_simplify)
