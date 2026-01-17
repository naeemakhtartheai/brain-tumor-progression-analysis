import torch
from monai.networks.nets import UNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model(model_path):
    model = UNet(
        spatial_dims=3,
        in_channels=4,
        out_channels=1,
        channels=(16,32,64,128,256),
        strides=(2,2,2,2),
        num_res_units=2
    ).to(DEVICE)

    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    return model
