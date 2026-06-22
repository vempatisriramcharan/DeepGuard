import albumentations as A
from albumentations.pytorch import ToTensorV2

def get_image_transforms(image_size=224, is_train=True):
    """
    Returns albumentations transforms for image processing.
    """
    if is_train:
        return A.Compose([
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.GaussianBlur(p=0.1),
            A.ImageCompression(quality_lower=60, quality_upper=100, p=0.2),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])
    else:
        return A.Compose([
            A.Resize(image_size, image_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])

def get_video_transforms(image_size=224, is_train=True):
    """
    Video transforms applied to each frame individually.
    """
    # Reusing image transforms for frames
    return get_image_transforms(image_size, is_train)
