U-Net is a popular model for image segmentation. Let’s break it down into steps we can go through together with numerical examples later.

Here are the steps we’ll follow:

# 🔄 1. Input and Preprocessing
Understand the shape and content of the input image (e.g., 572×572 pixels).

Normalize or rescale pixel values.

🧱 2. Contracting Path (Encoder)
Apply convolutions and ReLU activation.

Use max pooling to reduce spatial dimensions.

Keep track of outputs for skip connections.

🔀 3. Bottleneck
Apply more convolutions with no pooling.

This is the deepest part of the U.

🧱 4. Expanding Path (Decoder)
Use transposed convolutions to upsample.

Concatenate with saved outputs from encoder (skip connections).

Apply more convolutions.

🎯 5. Output Layer
Final 1×1 convolution to map to desired output classes (e.g., segment foreground/background).

Output shape is usually the same spatial size as input.

📉 6. Loss Function
Use a function like cross-entropy or Dice loss to measure prediction error.

🧠 7. Backpropagation and Optimization
Adjust weights using optimizer like Adam.

Train on a dataset with input and target masks.

# U-Net
Here’s a high‑level walkthrough of U‑Net’s “U‑shaped” encoder–decoder architecture, followed by a few simple Python snippets you can run interactively to inspect exactly what’s in each layer of your UNet instance.

### 1. U‑Net architecture overview
Contracting path (encoder)

A sequence of down‑sampling steps, each of which halves the spatial dimensions (with a 2×2 max‑pool) and doubles the number of feature channels.

At each level you do two 3×3 convolutions (with padding=1), each followed by batch‑norm and ReLU → this is the DoubleConv block.

### 2. Bottleneck

At the bottom of the “U”, you have the deepest feature map (smallest H×W, largest channel count).

This acts as the bridge between encoder and decoder.

### 3. Expansive path (decoder)

Each up‑step begins with either a learnable transposed‑conv or bilinear upsample (×2).

You then concatenate the corresponding feature map from the contracting path (the skip‑connection!), so the network can combine coarse, high‑level features with fine, low‑level details.

A DoubleConv follows the concatenation to mix them and reduce the channel count again.

### 4.Final 1×1 conv

Maps from the last feature map’s channels down to the number of output classes (e.g. 1 for a binary mask).

Visually it looks like:

```text
 Input → [64] → [128] → [256] → [512] → [512]
           ↓        ↓        ↓        ↓
         ← Up ←   ← Up ←   ← Up ←   ← Up ←  → Output

```
– where each bracket [C] denotes the number of feature channels at that stage, and arrows represent down/up sampling.

---
In U‑Net’s decoder (“up‑step”) you have two common ways to double the spatial size of your feature maps:

## 1. Transposed convolution (“deconvolution”)
A ConvTranspose2d layer learns a set of small filters that—when “applied backwards”—both up‑sample and convolve your input. Concretely, for

```python
nn.ConvTranspose2d(in_channels=1,
                   out_channels=1,
                   kernel_size=2,
                   stride=2,
                   padding=0)

```

<img width="1648" height="896" alt="image" src="https://github.com/user-attachments/assets/291ce03c-2da8-4775-b504-7e5af1340a67" />
---
When we say a transposed convolution is “applied backwards,” the easiest way to see it is to write a regular 1D convolution as a matrix‑multiply, then notice that up‑sampling with learned weights is exactly multiplying by the transpose of that matrix.

<img width="1452" height="970" alt="image" src="https://github.com/user-attachments/assets/7386f3d6-4cbd-4aee-a16a-b4c0a917c9cd" />

<img width="1626" height="724" alt="image" src="https://github.com/user-attachments/assets/990af701-7373-49ca-8bad-12bf45c8f99e" />

<img width="1610" height="1062" alt="image" src="https://github.com/user-attachments/assets/045ff961-7d75-4c39-a7f5-06260219499c" />

4. Quick NumPy check
If you’d like to tinker in Python, here’s a short NumPy snippet you can paste into an interactive session to see both the forward‑conv matrix and its transpose doing the up‑sample:

```python
import numpy as np

# 1D example
x = np.array([1,2,3])
k = np.array([1,2])
# build forward-conv matrix C (stride=1)
C = np.array([[1,2,0],
              [0,1,2]])
y = C.dot(x)     # [5,8]
y_up = C.T.dot(y)  # [5,18,16]

print("Forward output:", y)
print("Transposed‑conv output:", y_up)

```
---

# Bilinear Interpolation
So in bilinear interpolation, we estimate a point using its 4 closest neighbors. It’s called “bi” because it does this in 2 directions: first in x (horizontal), then in y (vertical).

Let’s start with a tiny 2×2 image:

```text
Original Image (2×2):
[ [1, 2],
  [3, 4] ]

```
We’ll upsample it to 3×3 using bilinear interpolation.

## Step 1: Label positions
We imagine this 2×2 image sits on a grid:

```bash
(0,0) = 1     (1,0) = 2  
(0,1) = 3     (1,1) = 4

```
We're creating a new 3×3 image, so we need to compute pixel values at new spots.

Let’s pick a new pixel — say at (0.5, 0.5) (center of the 3×3).
We now want to interpolate its value using the 4 known corner points.

Can you find out:

- What are the 4 surrounding values?

- What is the horizontal interpolation between 1 and 2 at y = 0.5?

- What is the horizontal interpolation between 3 and 4 at y = 0.5?

Just one tiny twist: when we do bilinear interpolation, we don’t just average the row and column separately — instead, we do:

✅ Step-by-step formula:
Let’s call the 4 corner values:

```bash
Q11 = value at (0,0) = 1  
Q21 = value at (1,0) = 2  
Q12 = value at (0,1) = 3  
Q22 = value at (1,1) = 4  

```
We want to estimate the value at point (x=0.5, y=0.5).

Step 1: Interpolate in x-direction (left to right)
At y=0, between Q11 and Q21:

```bash
R1 = (1 − 0.5) × 1 + 0.5 × 2 = 0.5 × 1 + 0.5 × 2 = 1.5

```
At y=1, between Q12 and Q22:

```bash
R2 = (1 − 0.5) × 3 + 0.5 × 4 = 0.5 × 3 + 0.5 × 4 = 3.5

```
Step 2: Interpolate in y-direction (top to bottom)

Now interpolate between R1 and R2:

```bash
P = (1 − 0.5) × R1 + 0.5 × R2 = 0.5 × 1.5 + 0.5 × 3.5 = 2.5

```
✅ So value at (0.5, 0.5) is 2.5


 Let’s slow down and break this carefully. 🐢💡

We’re interpolating between two values:

Q11 = 1 at x=0

Q21 = 2 at x=1

Now we want the value at x=0.5 — halfway between them.

Why multiply like this?
This is called a weighted average.

We give:

More weight to the closer point

Less weight to the farther point

At x = 0.5:

Distance to Q11 (x=0) = 1 − 0.5 = 0.5

Distance to Q21 (x=1) = 0.5 − 0 = 0.5

Since both are equal, we do:

```bash
0.5 × Q11 + 0.5 × Q21 = 0.5 × 1 + 0.5 × 2 = 1.5

```

✅ If we were at x = 0.25, then:

- Closer to Q11, so we’d do:

```bash
0.75 × Q11 + 0.25 × Q21 = 0.75 × 1 + 0.25 × 2 = 1.25

```
So we always multiply each corner by how close we are to it!

---

# U-Net--code

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# ——— building blocks ———

class DoubleConv(nn.Module):
    """(Conv → BN → ReLU) × 2"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_ch,  out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    """Downscaling with maxpool then DoubleConv"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch)
        )
    def forward(self, x):
        return self.maxpool_conv(x)

class Up(nn.Module):
    """Upscaling then DoubleConv"""
    def __init__(self, in_ch, out_ch, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_ch, out_ch)
        else:
            self.up = nn.ConvTranspose2d(in_ch//2, in_ch//2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # pad if needed
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX//2, diffX - diffX//2,
                        diffY//2, diffY - diffY//2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class OutConv(nn.Module):
    """1×1 convolution to map to output channels"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1)
    def forward(self, x):
        return self.conv(x)


# ——— U‑Net model ———

class UNet(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=True):
        super().__init__()
        self.inc    = DoubleConv(n_channels, 64)
        self.down1  = Down(64, 128)
        self.down2  = Down(128, 256)
        self.down3  = Down(256, 512)
        self.down4  = Down(512, 512)
        self.up1    = Up(1024, 256, bilinear)
        self.up2    = Up(512,  128, bilinear)
        self.up3    = Up(256,   64, bilinear)
        self.up4    = Up(128,   64, bilinear)
        self.outc   = OutConv(64, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x  = self.up1(x5, x4)
        x  = self.up2(x,  x3)
        x  = self.up3(x,  x2)
        x  = self.up4(x,  x1)
        logits = self.outc(x)
        return logits

# ——— instantiate and give “random” weights ———

# 1. create model
model = UNet(n_channels=3, n_classes=1)

# 2. define a random initialisation routine
def init_random(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        # normal init with mean=0, std=0.02
        nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.constant_(m.bias, 0)

# 3. apply it to every sub-module
model.apply(init_random)

# 4. quick sanity check: forward a dummy tensor
dummy_in = torch.randn(1, 3, 128, 128)   # batch of 1, 128×128 RGB
dummy_out = model(dummy_in)
print(f"Output shape: {dummy_out.shape}")  # should be [1,1,128,128]

```


```python
# 1) Print the whole module tree
print(model)

```
# Output
UNet(
  (inc): DoubleConv(
    (double_conv): Sequential(
      (0): Conv2d(3, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
      (1): BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
      (2): ReLU(inplace=True)
      (3): Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
      (4): BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
      (5): ReLU(inplace=True)
    )
  )
  (down1): Down(
    (maxpool_conv): Sequential(
      (0): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
      (1): DoubleConv(
        (double_conv): Sequential(
          (0): Conv2d(64, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
          (1): BatchNorm2d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
          (2): ReLU(inplace=True)
          (3): Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
          (4): BatchNorm2d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
          (5): ReLU(inplace=True)
        )
      )
    )
  )
  (down2): Down(
    (maxpool_conv): Sequential(
      (0): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
      (1): DoubleConv(
        (double_conv): Sequential(
          (0): Conv2d(128, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
          (1): BatchNorm2d(256, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
          (2): ReLU(inplace=True)
          (3): Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
          (4): BatchNorm2d(256, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
          (5): ReLU(inplace=True)
        )
      )
    )
  )
  (down3): Down(
    (maxpool_conv): Sequential(
      (0): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
      (1): DoubleConv(
        (double_conv): Sequential(
          (0): Conv2d(256, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
          (1): BatchNorm2d(512, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
          (2): ReLU(inplace=True)
          (3): Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
          (4): BatchNorm2d(512, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
          (5): ReLU(inplace=True)
        )
      )
    )
  )
  (down4): Down(
    (maxpool_conv): Sequential(
      (0): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
      (1): DoubleConv(
        (double_conv): Sequential(
          (0): Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
          (1): BatchNorm2d(512, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
          (2): ReLU(inplace=True)
          (3): Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
          (4): BatchNorm2d(512, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
          (5): ReLU(inplace=True)
        )
      )
    )
  )
  (up1): Up(
    (up): Upsample(scale_factor=2.0, mode='bilinear')
    (conv): DoubleConv(
      (double_conv): Sequential(
        (0): Conv2d(1024, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        (1): BatchNorm2d(256, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        (2): ReLU(inplace=True)
        (3): Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        (4): BatchNorm2d(256, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        (5): ReLU(inplace=True)
      )
    )
  )
  (up2): Up(
    (up): Upsample(scale_factor=2.0, mode='bilinear')
    (conv): DoubleConv(
      (double_conv): Sequential(
        (0): Conv2d(512, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        (1): BatchNorm2d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        (2): ReLU(inplace=True)
        (3): Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        (4): BatchNorm2d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        (5): ReLU(inplace=True)
      )
    )
  )
  (up3): Up(
    (up): Upsample(scale_factor=2.0, mode='bilinear')
    (conv): DoubleConv(
      (double_conv): Sequential(
        (0): Conv2d(256, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        (1): BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        (2): ReLU(inplace=True)
        (3): Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        (4): BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        (5): ReLU(inplace=True)
      )
    )
  )
  (up4): Up(
    (up): Upsample(scale_factor=2.0, mode='bilinear')
    (conv): DoubleConv(
      (double_conv): Sequential(
        (0): Conv2d(128, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        (1): BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        (2): ReLU(inplace=True)
        (3): Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        (4): BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        (5): ReLU(inplace=True)
      )
    )
  )
  (outc): OutConv(
    (conv): Conv2d(64, 1, kernel_size=(1, 1), stride=(1, 1))
  )
)

---
# U-Net
Introduction to U-NetU-Net is a convolutional neural network (CNN) architecture designed primarily for biomedical image segmentation tasks. It was introduced in 2015 by Olaf Ronneberger, Philipp Fischer, and Thomas Brox in their paper "U-Net: Convolutional Networks for Biomedical Image Segmentation." The name "U-Net" comes from its U-shaped architecture, which combines a contracting path (to capture context) and an expansive path (to enable precise localization). It's particularly effective for tasks where you need to segment images pixel-by-pixel, such as identifying cells in microscopy images, and it performs well even with limited training data due to its efficient design and use of data augmentation.U-Net has become a foundational model in computer vision, influencing variants like U-Net++ and 3D U-Net for applications in medical imaging, autonomous driving, and satellite image analysis.ArchitectureThe U-Net architecture is symmetric and consists of two main parts: the contracting path (left side, encoder) and the expansive path (right side, decoder). These are connected via skip connections, which help preserve spatial information. The overall structure resembles a "U" because the encoder downsamples the input while the decoder upsamples it back to the original resolution.Here's a breakdown of the key components:Input: Typically a 2D image (e.g., 572x572 pixels for the original U-Net, but flexible). It can handle RGB or grayscale inputs.
Contracting Path (Encoder):This path captures high-level context by progressively reducing the spatial dimensions while increasing the number of feature channels.
It consists of repeated blocks (usually 4-5 levels deep).
Each block includes:Two 3x3 convolutions (with ReLU activation and padding to maintain size).
A 2x2 max pooling operation (stride 2) for downsampling, which halves the spatial dimensions.

Feature channels double after each downsampling (e.g., starting from 64, then 128, 256, 512, up to 1024 at the bottleneck).
Example flow: Input (572x572x1) → Conv block (570x570x64) → Pool (285x285x64) → Conv block (283x283x128) → ... → Bottleneck (28x28x1024).

Bottleneck:The deepest layer, connecting the encoder and decoder.
Consists of two 3x3 convolutions (e.g., 1024 channels) without pooling, capturing the most abstract features.

Expansive Path (Decoder):This path reconstructs the segmentation map by upsampling the feature maps back to the input resolution.
It mirrors the encoder with the same number of levels.
Each block includes:A 2x2 up-convolution (transposed convolution) or upsampling (e.g., bilinear) to double the spatial dimensions, halving the channels.
Concatenation with the corresponding feature map from the encoder via a skip connection (this copies and crops the encoder features to match dimensions, preserving fine-grained details lost during downsampling).
Two 3x3 convolutions (with ReLU) to refine the features.

Example flow: Bottleneck (28x28x1024) → Up-conv + Skip + Conv block (56x56x512) → Up-conv + Skip + Conv block (112x112x256) → ... → Output layer.

Output:A final 1x1 convolution layer maps the feature channels (e.g., 64) to the number of classes (e.g., 2 for binary segmentation).
Activation: Softmax for multi-class or sigmoid for binary.
Output shape matches the input (e.g., 388x388xC, where C is classes; cropped due to unpadded convolutions in the original design).

Skip Connections:These are crucial: They concatenate (not add) features from the encoder to the decoder at each level, allowing the model to combine low-level details (edges, textures) with high-level semantics (object context). This helps in precise boundary detection.

Total Parameters: The original U-Net has about 31 million parameters, but it's lightweight compared to deeper networks like ResNet.

The architecture can be visualized as follows (text-based diagram):

```text
Input Image
     |
[Conv + Conv] -> [Pool]  (Level 1: 64 channels)
     |                \
[Conv + Conv] -> [Pool]  (Level 2: 128 channels)  --> Skip to Decoder Level 2
     |                \
[Conv + Conv] -> [Pool]  (Level 3: 256 channels)  --> Skip to Decoder Level 3
     |                \
[Conv + Conv] -> [Pool]  (Level 4: 512 channels)  --> Skip to Decoder Level 4
     |
[Conv + Conv]           (Bottleneck: 1024 channels)
     |
[Up + Concat Skip + Conv + Conv]  (Level 4: 512 channels)
     |
[Up + Concat Skip + Conv + Conv]  (Level 3: 256 channels)
     |
[Up + Concat Skip + Conv + Conv]  (Level 2: 128 channels)
     |
[Up + Concat Skip + Conv + Conv]  (Level 1: 64 channels)
     |
[1x1 Conv] -> Segmented Output
```
<img width="1716" height="976" alt="image" src="https://github.com/user-attachments/assets/e53fd4b2-95b0-4fb2-83cd-db18ae710d1c" />
<img width="1590" height="844" alt="image" src="https://github.com/user-attachments/assets/1e7e844e-43a7-4e83-b564-90a75576cc1b" />
<img width="1530" height="498" alt="image" src="https://github.com/user-attachments/assets/635f37bf-d1ea-40e1-9a11-6de0873fed16" />
<img width="1698" height="802" alt="image" src="https://github.com/user-attachments/assets/197f3b52-222c-4f48-80d9-0ad186bf0fa0" />
<img width="1582" height="840" alt="image" src="https://github.com/user-attachments/assets/95b2f605-84f5-4953-86f4-71340dc21655" />
<img width="1676" height="746" alt="image" src="https://github.com/user-attachments/assets/f91c85d3-161e-454d-aa0a-172ec5f7da4d" />
<img width="1756" height="752" alt="image" src="https://github.com/user-attachments/assets/d50a2d09-bdc2-4859-94b8-88e6f7b6e81f" />
<img width="1614" height="342" alt="image" src="https://github.com/user-attachments/assets/12cfc8af-0715-47a2-ba75-9ed53725d3dc" />
<img width="1618" height="1042" alt="image" src="https://github.com/user-attachments/assets/fee7aede-2bab-46fc-9131-8f81f35427a2" />
<img width="1686" height="892" alt="image" src="https://github.com/user-attachments/assets/4dd4da45-1968-4321-b1c7-b7751552afea" />
<img width="1552" height="882" alt="image" src="https://github.com/user-attachments/assets/5983961e-60f5-4892-8ae6-808354762843" />
<img width="1564" height="962" alt="image" src="https://github.com/user-attachments/assets/923a2a06-9865-46ec-9a83-7b5512c20124" />
<img width="1760" height="880" alt="image" src="https://github.com/user-attachments/assets/b42b9c1e-7899-413f-b187-2484464a5350" />

<img width="1060" height="166" alt="image" src="https://github.com/user-attachments/assets/751ec421-afdb-4416-bea4-058e7f74237d" />
<img width="1492" height="958" alt="image" src="https://github.com/user-attachments/assets/73059464-3335-431e-a9b2-726d82498eb0" />
<img width="1408" height="934" alt="image" src="https://github.com/user-attachments/assets/1eeb3f71-bfcc-478f-ae1f-7cfc9c76da8b" />
<img width="854" height="150" alt="image" src="https://github.com/user-attachments/assets/919a29b6-75db-4aa7-bb80-2e504e5b65ad" />
<img width="870" height="1002" alt="image" src="https://github.com/user-attachments/assets/1642ee8f-e2d2-49c7-962a-f309cd7ab28e" />
<img width="1576" height="226" alt="image" src="https://github.com/user-attachments/assets/6c0e3a9d-387b-4b56-8f41-ce12dbcd2c21" />
<img width="1108" height="1010" alt="image" src="https://github.com/user-attachments/assets/bfeb1d31-055e-4bf0-8434-ec387ab16026" />
<img width="1142" height="182" alt="image" src="https://github.com/user-attachments/assets/683b7e10-26fc-4aa3-a9de-f600c3e4cd85" />

```text
tensor([[[[1.3061e+05, 2.2507e+05, 2.4350e+05, 1.6114e+05],
          [2.2478e+05, 3.7051e+05, 3.8203e+05, 2.4379e+05],
          [2.4379e+05, 3.8203e+05, 3.7051e+05, 2.2478e+05],
          [1.6114e+05, 2.4350e+05, 2.2507e+05, 1.3061e+05]],

         [[1.3061e+05, 2.2507e+05, 2.4350e+05, 1.6114e+05],
          [2.2478e+05, 3.7051e+05, 3.8203e+05, 2.4379e+05],
          [2.4379e+05, 3.8203e+05, 3.7051e+05, 2.2478e+05],
          [1.6114e+05, 2.4350e+05, 2.2507e+05, 1.3061e+05]],

         [[1.3061e+05, 2.2507e+05, 2.4350e+05, 1.6114e+05],
          [2.2478e+05, 3.7051e+05, 3.8203e+05, 2.4379e+05],
          [2.4379e+05, 3.8203e+05, 3.7051e+05, 2.2478e+05],
          [1.6114e+05, 2.4350e+05, 2.2507e+05, 1.3061e+05]],

         [[1.3061e+05, 2.2507e+05, 2.4350e+05, 1.6114e+05],
          [2.2478e+05, 3.7051e+05, 3.8203e+05, 2.4379e+05],
          [2.4379e+05, 3.8203e+05, 3.7051e+05, 2.2478e+05],
          [1.6114e+05, 2.4350e+05, 2.2507e+05, 1.3061e+05]],

         [[1.5412e+09, 1.5412e+09, 1.5412e+09, 1.5412e+09],
          [1.5412e+09, 1.5412e+09, 1.5412e+09, 1.5412e+09],
          [1.5412e+09, 1.5412e+09, 1.5412e+09, 1.5412e+09],
          [1.5412e+09, 1.5412e+09, 1.5412e+09, 1.5412e+09]],

         [[1.5412e+09, 1.5412e+09, 1.5412e+09, 1.5412e+09],
          [1.5412e+09, 1.5412e+09, 1.5412e+09, 1.5412e+09],
          [1.5412e+09, 1.5412e+09, 1.5412e+09, 1.5412e+09],
          [1.5412e+09, 1.5412e+09, 1.5412e+09, 1.5412e+09]],

         [[1.5412e+09, 1.5412e+09, 1.5412e+09, 1.5412e+09],
          [1.5412e+09, 1.5412e+09, 1.5412e+09, 1.5412e+09],
          [1.5412e+09, 1.5412e+09, 1.5412e+09, 1.5412e+09],
          [1.5412e+09, 1.5412e+09, 1.5412e+09, 1.5412e+09]],

         [[1.5412e+09, 1.5412e+09, 1.5412e+09, 1.5412e+09],
          [1.5412e+09, 1.5412e+09, 1.5412e+09, 1.5412e+09],
          [1.5412e+09, 1.5412e+09, 1.5412e+09, 1.5412e+09],
          [1.5412e+09, 1.5412e+09, 1.5412e+09, 1.5412e+09]]]])
```
<img width="1612" height="350" alt="image" src="https://github.com/user-attachments/assets/000d00ba-9521-4f3f-a1d6-cfee97e19a71" />
<img width="1030" height="794" alt="image" src="https://github.com/user-attachments/assets/41bfa627-0b73-4dd5-896a-f812dd95abc6" />

---
What is Bilinear Upsampling?Bilinear upsampling is a technique used to increase the resolution of an image or feature map by interpolating new pixel values based on the weighted average of neighboring pixels in the original input. It uses bilinear interpolation, which considers the four closest pixels (in 2D) and computes a value based on their distances.Key Idea: For each position in the output grid, map it back to coordinates in the input grid, then interpolate using horizontal and vertical linear interpolations.
Advantages: Smooth results, computationally efficient, commonly used in neural networks like U-Net for upsampling feature maps.
Modes: There are two common alignment modes:align_corners=True: Aligns the corner pixels of input and output, leading to exact matches at corners. This is simpler for manual calculation and often used in image processing.
align_corners=False: Centers the sampling, better for avoiding edge artifacts in some ML applications (e.g., in PyTorch's default for CNNs).

