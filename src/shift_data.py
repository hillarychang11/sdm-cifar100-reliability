"""Expanded corruption suite and a separate, explicitly preprocessed OOD dataset."""
from torchvision import datasets, transforms
from data import MEAN, STD

STANDARD_CORRUPTIONS = (
    'gaussian_noise', 'shot_noise', 'impulse_noise',
    'defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur',
    'snow', 'frost', 'fog', 'brightness',
    'contrast', 'elastic_transform', 'pixelate', 'jpeg_compression',
)
EXTRA_CORRUPTIONS = ('speckle_noise', 'gaussian_blur', 'spatter', 'saturate')
ALL_CORRUPTIONS = STANDARD_CORRUPTIONS + EXTRA_CORRUPTIONS


class FashionMNISTHTTPS(datasets.FashionMNIST):
    # Official dataset repository over HTTPS; torchvision still checks resource MD5s.
    mirrors = ['https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/']


def fashion_dataset(root):
    # Different input domain: 28x28 grayscale clothing -> 32x32 replicated RGB.
    # Resizing/color conversion can themselves make this OOD task easier.
    tf = transforms.Compose([transforms.Resize((32,32)), transforms.Grayscale(num_output_channels=3),
                             transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    return FashionMNISTHTTPS(root=root, train=False, download=True, transform=tf)
