import os
import sys

# import inference code
sys.path.append("notebook")
from inference import Inference, load_image, load_single_mask

# load model
# tag = "hf"
# config_path = f"checkpoints/{tag}/pipeline.yaml"
# inference = Inference(config_path, compile=False)

ckpt_path = os.path.join(os.environ.get("SIMUSCENE_CKPT_ROOT", "../../../../checkpoints"), "sam-3d-objects") + "/"
config_path = f"{ckpt_path}checkpoints/pipeline.yaml"
inference = Inference(config_path, compile=False)


# load image (RGBA only, mask is embedded in the alpha channel)
image = load_image("notebook/images/shutterstock_stylish_kidsroom_1640806567/image.png")
mask = load_single_mask("notebook/images/shutterstock_stylish_kidsroom_1640806567", index=14)



# run model
output = inference(image, mask, seed=42)

# breakpoint()

# export gaussian splat
output["gs"].save_ply(f"splat.ply")
print("Your reconstruction has been saved to splat.ply")
