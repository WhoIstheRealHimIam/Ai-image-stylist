from diffusers import StableDiffusionPipeline
import torch
from PIL import ImageEnhance, ImageFilter

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float32
).to("cpu")


def generate_image(prompt):
    return pipe(prompt).images[0]


def post_process(image, mode="daylight"):
    if mode == "night":
        
        brightness_factor = 0.9      
        contrast_factor = 1.4        
        blur_radius = 0.5

    elif mode == "daylight":
        
        brightness_factor = 1.3      
        contrast_factor = 1.1        
        blur_radius = 1

    else:
        raise ValueError("Must be 'night' or 'daylight'")

    enhancer = ImageEnhance.Brightness(image)
    image = enhancer.enhance(brightness_factor)

    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(contrast_factor)

    image = image.filter(ImageFilter.GaussianBlur(blur_radius))
    return image


prompt = input("Enter a description: ")
mode = input("Choose mode (night/daylight): ").strip().lower()

img = generate_image(prompt)
img = post_process(img, mode)
img.show()
