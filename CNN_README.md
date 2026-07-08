# 🔲 Manual Convolution in Python

A from-scratch implementation of 2D convolution using plain Python lists and nested loops — no NumPy, no TensorFlow, no shortcuts.

---

## 📌 Project Overview

Most people learn CNNs by calling `Conv2D()` and moving on. This project goes deeper — building the convolution operation from absolute scratch to understand what is actually happening inside a Convolutional Neural Network at the mathematical level.

| Item | Detail |
|---|---|
| **Language** | Python (plain lists only) |
| **Libraries used** | None |
| **Input** | 3×3 image, 2×2 kernel |
| **Output** | 2×2 convolved result |
| **Expected Output** | `[6, 8]` / `[12, 14]` |

---

## 📂 Project Structure

```
manual-convolution-python/
│
├── CNN_assignment.ipynb    # Full notebook with function, hand checks, and solution
└── README.md               # Project documentation
```

---

## 🧠 What is a Convolution?

A convolution slides a small filter (kernel) over an image, multiplies overlapping numbers at each position, sums them up, and stores the result. It is the core operation that allows CNNs to detect edges, shapes, and patterns in images.

```
IMAGE (3×3)          KERNEL (2×2)
1  2  3              1  0
4  5  6      ×       0  1
7  8  9
```

At each position, multiply and sum:

```
Top-left:                    Top-right:
1  2     ×     1  0          2  3     ×     1  0
4  5           0  1          5  6           0  1

(1×1)+(2×0)+(4×0)+(5×1)=6   (2×1)+(3×0)+(5×0)+(6×1)=8

Bottom-left:                 Bottom-right:
4  5     ×     1  0          5  6     ×     1  0
7  8           0  1          8  9           0  1

(4×1)+(5×0)+(7×0)+(8×1)=12  (5×1)+(6×0)+(8×0)+(9×1)=14
```

**Final output:**
```
[6,  8 ]
[12, 14]
```

---

## ⚙️ The Function

```python
def convolve(image, kernel):
    # Step 1: Figure out the output size
    img_size    = len(image)
    k_size      = len(kernel)
    output_size = img_size - k_size + 1   # 3 - 2 + 1 = 2

    # Step 2: Create empty output
    output = []

    # Step 3: Loop through each output position
    for i in range(output_size):
        row = []
        for j in range(output_size):

            # Step 4: Multiply overlapping numbers and sum them
            total = 0
            for x in range(k_size):
                for y in range(k_size):
                    total += image[i+x][j+y] * kernel[x][y]

            row.append(total)
        output.append(row)

    return output
```

---

## 📐 Output Size Formula

```
output_size = image_size - kernel_size + 1
```

| Image size | Kernel size | Output size |
|---|---|---|
| 3 | 2 | 3-2+1 = **2** |
| 5 | 3 | 5-3+1 = **3** |
| 7 | 3 | 7-3+1 = **5** |
| 4 | 2 | 4-2+1 = **3** |

The `+1` counts the starting position before any steps — without it you always undercount by one output position.

---

## 🎯 Learning Objectives

1. **Build intuition for convolution** — slide a window, multiply, sum, move. Demystifies the CNN black box
2. **Connect output size to input and kernel size** — derive the formula from first principles rather than memorising it
3. **Practice nested loop logic** — 4 levels of looping with careful index tracking (`image[i+x][j+y]`)
4. **Bridge hand calculation to code** — verify every output value manually before trusting the function

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/Origin132/manual-convolution-python.git
cd manual-convolution-python
```

### 2. Open the notebook
Open `CNN_assignment.ipynb` in Jupyter, Google Colab, or Kaggle and run all cells.

### 3. Expected output
```
[6, 8]
[12, 14]
```

---

## 💡 Why This Matters

Every major computer vision model — ResNet, VGG, YOLO, EfficientNet — is built on this exact operation. Understanding convolution at this level means:

- You know **why CNNs detect edges and shapes**
- You understand **what kernel weights actually do**
- You can reason about **stride and padding** from first principles
- You stop treating deep learning libraries as a black box

---

## 🛠️ Tech Stack

- Python 3.10
- No external libraries

---

## 👤 Author

**Sambo Bashir**
Aspiring AI/ML Engineer | Deep Learning Practitioner

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://linkedin.com/in/your-profile)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black)](https://github.com/Origin132)
