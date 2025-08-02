from PIL import Image

# Loop through image files named "1.jpeg" to "9.jpeg"
for i in range(1, 10):
    # Open the image
    img = Image.open(f"MNISTp/{i}.jpg")
    
    # Resize the image to 28x28 pixels
    img_resized = img.resize((28, 28))
    
    # Save the resized image with a new name
    img_resized.save(f"MNISTp/{i}_resized.jpg")

print("All images have been resized to 28x28 pixels.")