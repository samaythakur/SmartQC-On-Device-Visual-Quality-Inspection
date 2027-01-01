# SmartQC: On-Device Visual Quality Inspection

SmartQC is an offline Windows application that uses computer vision to detect mold on bread. It highlights the area behind each decision and sends uncertain cases to a person. On 98 validation photos, it classified 97 correctly.

[Web demo](https://smartqc-on-device-visual-quality-inspection.streamlit.app/) | [Report](SmartQC_Project_Report.pdf) | [Slides](SmartQC_Pitch.pdf) | [Video](https://samaythakur.vercel.app/media/smartqc_video.mp4) | [Project page](https://samaythakur.vercel.app/#smartqc)

| Made for | When | Tools |
|---|---|---|
| Qualcomm Snapdragon AI Lab Build & Present Challenge | September – October 2026 | Python, PyTorch, ONNX, Qualcomm AI Hub, PyQt5, OpenCV, scikit-learn, SQLite |

## Demonstration

[![SmartQC checking a moldy slice of bread, then showing the heatmap and a batch run](Images/demo.gif)](https://samaythakur.vercel.app/media/smartqc_video.mp4)

*The Windows app, sped up 8 times. [Watch the full video](https://samaythakur.vercel.app/media/smartqc_video.mp4).*

### Try the web demo

1. Open [moldy_bread_slice.jpg](Images/moldy_bread_slice.jpg) and press the download button.
2. Open the [web demo](https://smartqc-on-device-visual-quality-inspection.streamlit.app/). It may take a minute to start.
3. Upload the photo and press **Run Inspection**. It should say **Defective**.

[<img src="Images/web_demo.jpg" alt="The web demo marking the sample photo as defective" width="700">](https://smartqc-on-device-visual-quality-inspection.streamlit.app/)

*The web demo after checking the sample photo. This photo is also in the training dataset, so it shows how the demo works, not how accurate it is. Photo: [Slice of bread with mould (1)](https://commons.wikimedia.org/wiki/File:Slice_of_bread_with_mould_%281%29.jpg) by Vincent van Zeijst, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), resized.*

## Introduction

Small food producers usually inspect bread by eye. Over a long shift, people become tired, and some moldy slices pass unnoticed. Industrial inspection machines are too expensive for them, and cloud-based AI needs an internet connection and sends their photos to outside servers.

This project examines whether a standard laptop can perform the inspection on its own. I developed it for the Qualcomm Snapdragon AI Lab Build & Present Challenge.

## Approach

Mold changes the color and the texture of bread, and a photo stores both as numbers. A model can therefore learn to separate good slices from defective ones by studying labeled photos.

The dataset has 649 photos, of which 297 are fresh and 352 are moldy. This is small for training a network from the beginning, so I used transfer learning. I selected [MobileNetV2](https://arxiv.org/abs/1801.04381), which has already learned from general images, and trained it further on the bread photos.

## System design

The user takes a webcam frame or uploads a photo. The application resizes it to 224 × 224 pixels, and the model returns a class, a confidence score and the time taken.

If the confidence is below 70%, the photo is marked as uncertain and a person makes the decision. This limit was included because accepting a moldy slice is a more serious error than inspecting a good slice twice. A heatmap, produced with [Grad-CAM](https://arxiv.org/abs/1610.02391), shows the area that influenced the decision most.

## Results

The photos were divided into 80% for training and 20% for validation. A later review found that 31 of the 129 validation photos had a copy or a near copy in the training set. I removed them and repeated the evaluation on the remaining 98.

| Measure | Result on 98 photos |
|---|---|
| **Photos classified correctly** | 97 (99.0%) |
| **Fresh slices accepted** | 40 of 40 |
| **Moldy slices** | 54 caught, 3 sent to a person, 1 missed |
| **Typical time per photo** | 4.5 ms on a laptop CPU |

Because 98 photos is a small sample, the 95% confidence interval is about 94% to 99.8%.

## Limitations and future work

The same validation photos were used to choose the best version of the model, so the result may be slightly better than on completely new photos. The model was trained only on bread and has not been tested under different lighting or in other kitchens. A version for Snapdragon laptops was compiled on Qualcomm AI Hub, but it has not yet been run on one.

Future work will evaluate the model on new photos from a working kitchen, and then with a small group of food producers.

## Conclusion

Mold on bread can be classified accurately on a standard laptop, within a small test. The project also shows that a dataset must be checked for duplicate photos before a reported accuracy can be trusted.

The [project page](https://samaythakur.vercel.app/#smartqc) gives the complete explanation, with pictures and references.

## Technical details

Select a line to open it.

<details>
<summary><b>Features</b></summary>

| Feature | What it does |
|---|---|
| **Live or uploaded photo** | Checks a webcam frame or a photo, and shows the label, confidence and time taken |
| **Confidence threshold** | A slider from 50% to 99%. Anything below it is marked Uncertain instead of being guessed |
| **Batch inspection** | Checks a whole folder, shows a summary and exports a CSV file |
| **Heatmap (Grad-CAM)** | Shows which part of the photo influenced the decision |
| **History** | Saves the time, label, confidence and speed of each check on the laptop |
| **Defect-rate trend** | Charts how the share of defective items changes over time |

</details>

<details>
<summary><b>All measurements</b></summary>

| Test | Result |
|---|---|
| **Original validation split, 129 photos** | 128 correct, 99.2% |
| **Same split without copies, 98 photos** | 97 correct, 99.0% |
| **Moldy slices in that set, 58 photos** | 54 caught, 3 sent to a person, 1 missed |
| **Fresh slices in that set, 40 photos** | None wrongly rejected |

Some photos appeared more than once in the dataset, so 31 validation photos had a copy or near copy in the training set. The result on 98 photos does not include them.

An earlier batch run marked 343 of 352 moldy photos as defective. Most of those photos were also used for training, so it is not treated as an independent test.

</details>

<details>
<summary><b>Preparation for Snapdragon</b></summary>

- Exported the model to ONNX as one file, with a fixed photo size of 224 × 224.
- Sent it to Qualcomm AI Hub to compile for a Snapdragon X Elite laptop. The job finished with the status Results Ready.
- The app’s menu lists both CPU and NPU, but the NPU option is not connected yet. Every inspection runs on the CPU.
- My laptop does not have a Snapdragon chip, so the NPU version has been compiled but not yet run.

</details>

<details>
<summary><b>Report corrections</b></summary>

| The report says | The project files show |
|---|---|
| **359 fresh and 290 moldy photos** | 297 fresh and 352 moldy. The total of 649 is right |
| **The 352-photo batch was independent of the training data** | All 352 photos are in the project’s own dataset |
| **The model was quantized** | It was compiled for Snapdragon, not quantized |

I checked the project again after submitting the report. This page uses the corrected facts.

</details>

<details>
<summary><b>Terms</b></summary>

| Term | Definition |
|---|---|
| **CNN** | A convolutional neural network is a model that learns patterns in images. |
| **MobileNetV2** | MobileNetV2 is a small CNN designed for phones and laptops. |
| **Transfer learning** | Transfer learning starts from a model that already knows general images and teaches it a new task. |
| **ONNX** | Open Neural Network Exchange is a common file format for models. |
| **NPU** | A neural processing unit is the part of a chip made for running AI models. |
| **Grad-CAM** | Grad-CAM is a heatmap of the image areas that influenced the decision. |
| **Validation set** | The validation set contains the photos kept aside to check the model during training. |
| **Confidence interval** | A confidence interval is the range in which the true accuracy is likely to be. |
| **Epoch** | An epoch is one full pass through the training photos. |
| **Precision and recall** | Precision shows how often a “defective” result is correct. Recall shows how many of the moldy slices were found. |
| **Quantization** | Quantization stores a model in smaller numbers so that it runs faster. It has not been done in this project yet. |

</details>

## How to run it

You need Windows and Python 3. Run every command from the main project folder.

### 1. Install

```bat
python -m venv venv
venv\Scripts\activate
pip install -r app\requirements.txt
pip install torch torchvision onnx onnxscript
```

### 2. Prepare the model

The trained weights are in `streamlit_demo`. These commands turn them into the ONNX file that the app needs.

```bat
copy streamlit_demo\smartqc_weights.pt model\
python export_onnx.py
python verify_onnx.py
copy model\smartqc_model.onnx app\model\
copy model\smartqc_weights.pt app\model\
```

### 3. Start the app

```bat
cd app
python smartqc_main.py
```

### Run the web demo instead

```bat
pip install -r streamlit_demo\requirements.txt
streamlit run streamlit_demo\app.py
```

<details>
<summary><b>Train and test the model again</b></summary>

1. In `Dataset-Fresh & Mold Bread Images`, right-click each zip file and choose **Extract All**. Keep the folder name that Windows suggests. You should then have two folders side by side, `Fresh Bread(Good Bread) Images` and `Mold Bread(Bad Bread) Images`, with the photos directly inside them.
2. Run `python train.py`. It saves the weights in `model`.
3. Run `pip install scikit-learn`, then `python eval_metrics.py` to see the results on the validation photos.
4. To compile for Snapdragon, get a Qualcomm AI Hub token, then run:

```bat
pip install qai-hub
qai-hub configure --api_token YOUR_TOKEN
python aihub_compile.py
```

</details>

## Repository contents

| File or folder | What it is |
|---|---|
| [app](app) | The Windows app and the heatmap code |
| [streamlit_demo](streamlit_demo) | The web demo and the trained weights |
| [train.py](train.py) | Data split, model and training settings |
| [eval_metrics.py](eval_metrics.py) | Measures the model on the validation photos |
| [export_onnx.py](export_onnx.py), [verify_onnx.py](verify_onnx.py) | Convert the model to ONNX and check it |
| [aihub_compile.py](aihub_compile.py) | Compiles the model for Snapdragon |
| [list_devices.py](list_devices.py), [find_windows_device.py](find_windows_device.py) | Look up device names in Qualcomm AI Hub |
| [Batch results](app/smartqc_batch_results.csv) | Result and confidence for all 352 moldy photos |
| [Report](SmartQC_Project_Report.pdf) | Method, results and limits |
| Slides: [PDF](SmartQC_Pitch.pdf), [PowerPoint](SmartQC_Pitch.pptx) | The short presentation |

---

Built by [Samay Thakur](https://github.com/samaythakur). More projects on [samaythakur.vercel.app](https://samaythakur.vercel.app/).
