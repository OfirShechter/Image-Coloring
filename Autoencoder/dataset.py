from concurrent.futures import ThreadPoolExecutor

import os
from torch.utils.data import Dataset
from torchvision.io import read_image, ImageReadMode
from torch import from_numpy
from skimage.color import rgb2lab
from torchvision.transforms.functional import resize, to_tensor, rgb_to_grayscale
from PIL import Image, ImageOps

from tqdm import tqdm

class ColorizationDataset(Dataset):
    def __init__(self, image_size, images_directory=None, image_paths=None):
        """
        A PyTorch Dataset for image colorization tasks.
        Images are read from jpg files and stored in LAB format.

        Initialization supports two ways of specifying the image set:
        - By passing a root directory, from which all '.jpg' images in the root and
        its subdirectories are collected.
        - By passing an explicit list of image file paths.

        Args:
            image_size (int): Target image size in each dimension (height, width). Scaling does not occur in this class (it is assumed that images are already in the passed size).
            images_directory (str, optional): Root directory containing jpg images.
                All subdirectories are scanned recursively. Cannot be used together
                with 'image_paths'.
            image_paths (list[str], optional): Explicit list of image file paths.
                Cannot be used together with 'images_directory'.
        """
        if images_directory is not None and image_paths is not None:
            raise ValueError("can't use both images_directory and image_paths")
        if images_directory is None and image_paths is None:
            raise ValueError("either images_directory or image_paths must be passed")

        self._image_size = image_size

        if images_directory is not None:
            directories = [images_directory]
            for root, dirs, _ in os.walk(images_directory):
                for d in dirs:
                    directories.append(os.path.abspath(os.path.join(root, d)))

            #get the paths of all images from all directories
            self._image_paths = [os.path.join(dir_path, file_name)
                                for dir_path in directories
                                for file_name in os.listdir(dir_path)
                                if file_name.lower().endswith(".jpg") and os.path.isfile(os.path.join(dir_path, file_name))
            ]
        else:
            self._image_paths = image_paths.copy()

        self._create_images_arrays()

    def __len__(self):
        """
        Returns the length of the dataset.
        :return: The length of the dataset.
        """
        return len(self._image_paths)

    def __getitem__(self, index):
        return self._grayscale_tensors[index], self._colored_tensors[index]

    def _load_image(self, path):
        img = Image.open(path)
        img = ImageOps.exif_transpose(img)  # Correct orientation based on EXIF
        # img = img.resize((self._image_size, self._image_size), Image.BILINEAR)
        img_rgb = to_tensor(img)

        image = from_numpy(rgb2lab(img_rgb.permute(1, 2, 0))).permute(2, 0, 1)

        # The color image consists of the 'a' and 'b' parts of the LAB format.
        color_image = image[1:, :, :]
        # The gray image consists of the `L` part of the LAB format.
        gray_image = image[0, :, :].unsqueeze(0)

        return gray_image, color_image

    def _create_images_arrays(self):
        """
        preloads grayscale and colored tensors for faster __getitem__ calls
        """
        self._grayscale_tensors = []
        self._colored_tensors = []

        # Use multithreading to load/transform images concurrently
        with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
            transformed_images = list(tqdm(
                executor.map(self._load_image, self._image_paths),
                total=len(self._image_paths),
                desc="Loading images"
            ))

        for img_gray, img_rgb in transformed_images:
            self._grayscale_tensors.append(img_gray)
            self._colored_tensors.append(img_rgb)