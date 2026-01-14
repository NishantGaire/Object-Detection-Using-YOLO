import os
from typing import Tuple, List
from PIL import Image

def read_image(file_path: str) -> Tuple[List[List[Tuple[int, int, int]]], int, int]:
    try:
        with Image.open(file_path) as img:
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            width, height = img.size
            pixel_data = list(img.getdata())
            image_data = [pixel_data[i * width:(i + 1) * width] for i in range(height)]
        
        return image_data, width, height
    except OSError as e:
        print(f"Error reading image {file_path}: {e}")
        return None, 0, 0
    except Exception as e:
        print(f"Error processing image {file_path}: {e}")
        return None, 0, 0

def save_image(image_data: List[List[Tuple[int, int, int]]], width: int, height: int, output_path: str):
    img = Image.new('RGB', (width, height))
    pixels = [pixel for row in image_data for pixel in row]
    img.putdata(pixels)
    img.save(output_path, 'JPEG')

def resize_image(image_data: List[List[Tuple[int, int, int]]], new_width: int, new_height: int) -> List[List[Tuple[int, int, int]]]:
    height, width = len(image_data), len(image_data[0])
    new_image = []
    for i in range(new_height):
        row = []
        for j in range(new_width):
            old_i = int(i * height / new_height)
            old_j = int(j * width / new_width)
            row.append(image_data[old_i][old_j])
        new_image.append(row)
    return new_image

def autocontrast_image(image_data: List[List[Tuple[int, int, int]]]) -> List[List[Tuple[int, int, int]]]:
    min_value = 255
    max_value = 0
    for row in image_data:
        for pixel in row:
            pixel_value = sum(pixel) // 3
            min_value = min(min_value, pixel_value)
            max_value = max(max_value, pixel_value)
    
    new_image = []
    for row in image_data:
        new_row = []
        for pixel in row:
            pixel_value = sum(pixel) // 3
            new_value = int(((pixel_value - min_value) * 255) / (max_value - min_value))
            new_pixel = tuple(int((new_value / 255) * component) for component in pixel)
            new_row.append(new_pixel)
        new_image.append(new_row)
    
    return new_image


def process_images(input_folder: str, output_folder: str):
    os.makedirs(output_folder, exist_ok=True)
    for filename in os.listdir(input_folder):
        try:
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename)
            
            image_data  = read_image(input_path)
            
            resized_image = resize_image(image_data, 640, 640)
            
            contrast_adjusted_image = autocontrast_image(resized_image)
            
            save_image(contrast_adjusted_image, 640, 640, output_path)
            
            print(f"Processed and saved: {output_path}")
        except Exception as e:
            print(f"Error processing {filename}: {e}")

input_folder_path = r"C:\Users\nisha\OneDrive\Desktop\data\train\images"
output_folder_path = r"C:\Users\nisha\OneDrive\Desktop\data\preprocessed"

process_images(input_folder_path, output_folder_path)

