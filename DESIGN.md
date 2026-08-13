# Design

## 1. Objective

The goal of this challenge was to build a small document-processing
pipeline that accepts a collection of images and produces structured
JSON for useful documents while rejecting images that are not
documents.

The input dataset contains a mixture of:

- Handwritten mechanic logs
- Printed vendor bills/invoices
- Meter/dashboard readings
- Non-document images such as tyres, batteries, and vehicle parts

The main engineering constraint is inference cost. The initial
baseline uses a large multimodal model for every image, while the
optimized experiments investigate whether inexpensive routing can
avoid unnecessary large-model calls without reducing accuracy.

## 2. Architecture

### Baseline

The baseline sends every image directly to the large multimodal model.

Image
  ↓
Large VLM
  ↓
Structured JSON

This represents the 1× baseline requested in the challenge.

### Routed Pipeline

The optimized prototype introduces a lightweight multimodal
classification stage before the large model.

Image
  ↓
Image normalization
  ↓
Small VLM (4B)
  ↓
┌───────────────────┴───────────────────┐
│                                       │
notUseful                              useful
│                                       │
STOP                                  Large VLM
                                        ↓
The motivation is to avoid invoking the larger model for images
that are clearly not useful documents.

## 3. Experiments

### Experiment V1 — Initial Routing

The first routing experiment used a 4B multimodal model to classify
each image as either `invoice` or `notUseful`.

Images classified as useful were passed to the larger multimodal
model for extraction.

Results:

- Images: 45
- 4B calls: 45
- Large-model calls: 39
- Total reported tokens: 63,615

### Experiment V2 — Improved Routing

The classifier/prompt was iterated to improve the rejection of
non-useful images.

Results:

- Images: 45
- 4B calls: 45
- Large-model calls: 34
- Total reported tokens: 59,243

Compared with V1, this reduced large-model calls from 39 to 34
and reduced total reported token usage by approximately 6.9%.

### Experiment V3 — Direct Large-Model Baseline

The baseline sends all 45 images directly to the large multimodal
model using the same extraction prompt used by the routed pipeline.

Results:

- Images: 45
- Large-model calls: 45
- Total reported tokens: 246,922

#### Example: Non-document rejection

A battery photograph was sent directly to the baseline VLM.

Rather than refusing the input, the model generated structured
information describing the battery, including its brand, physical
characteristics, terminals, and labels.

While much of this information may be visually correct, it is
irrelevant to the document extraction task.

The routed pipeline classifies this image as `notUseful` and
terminates processing before invoking the expensive extraction model.
## 4. Limitations

### Limited Dataset

The challenge dataset contains only a small number of images.
Therefore, I did not train a supervised image classifier from scratch.

A learned classifier could potentially replace the generative
4B routing model in a larger production dataset, but doing so
without sufficient representative training and validation data
would make the reported results unreliable.

### Routing Accuracy

The routing stage introduces an additional failure mode:
a useful document can be incorrectly classified as `notUseful`
and never reach the extraction model.

For this reason, routing should prioritize high recall for useful
documents rather than simply maximizing classification accuracy.

### Token Usage vs Monetary Cost

The experiments currently report model-reported input and output
token counts through Ollama.

These are used as a consistent proxy for inference usage during
experimentation. Actual monetary cost depends on the underlying
model/provider pricing and compute infrastructure.

### Small Evaluation Set

The reported results should not be interpreted as a general
benchmark. They describe behavior on the supplied challenge
dataset.

## 5. What I Would Do With Another Week

### Specialized Routing

Instead of binary routing, classify images into more specific
categories:

- `uselessThing`
- `meterReading`
- `docsImp`

This would allow each category to use a specialized processing
pipeline.

### OCR for Meter Readings

Meter/dashboard readings often contain relatively constrained
textual information.

I would benchmark a dedicated OCR pipeline against the multimodal
model for this category. If OCR achieves comparable accuracy at
lower latency and cost, meter readings could bypass the large VLM.

### Lightweight Vision Classifier

With a larger labeled dataset, I would replace the generative 4B
classifier with a lightweight vision classifier using transfer
learning.

The classifier would route images based on document type before
expensive multimodal inference.

### Confidence-Based Fallback

Low-confidence classifications could be sent to the 4B VLM or
directly to the large model rather than being rejected.

This would reduce the risk of silently dropping useful documents.

## 6. Stopping Point

The goal of the challenge is not to maximize the number of
components in the system, but to demonstrate measurable
engineering trade-offs.

I stopped the optimization work after establishing the routing
prototype and comparing it against the direct large-model
baseline.

Further optimization would require additional labeled data and
experimentation, particularly for specialized OCR routing and
learned image classification. I preferred not to introduce these
components without enough data to evaluate them reliably.
