Assignment 3
Assignment Logistics:
Deadline: Thu, Oct 30th, 8:59 pm, submitted to Gradescope. Please review the Honor Code and the late day policy in the Syllabus.

Submission:  Submit your notebooks both as .ipynb and as pdfs. That is, submit PytorchTraining.ipynb, PytorchTraining.pdf, BiasInVisionModels.ipynb, and BiasInVisionModels.pdf to "HW3" on Gradescope. Do not submit the dataset, or any dataset annotations. 

Google Colab: Remember to connect to a GPU runtime on Google Colab--model training will be incredibly slow otherwise. You can apply for the free version of Colab Pro for students hereLinks to an external site., to get GPU runtimes more quickly and reliably.

Annotations Agreement: Fill out the annotations download agreement form here.Links to an external site.

Note on Training Time: Training a CNN to desirable performance can take a while. Therefore we highly encourage you to start early and plan ahead and to properly debug each component of your code before training the model. Naively training a model and waiting to see if it fails or succeeds can be very time-consuming.

 

Code Structure
Access the notebooks here: PytorchTraining.ipynbLinks to an external site., BiasInVisionModels.ipynbLinks to an external site.

In each .ipynb file, sections to be filled in are marked with "TODO (problem number): [feature to implement]." 

 

Part 1: Training Vision Models with PyTorch (40 points)
(1.) Training a CNN. Before doing part a, make sure to run through all of the implemented CNNs and functions.

(a) (5 points)  Use nn.Sequential to define and train a three-layer ConvNet with this architecture.  

Hint: Look up https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.htmlLinks to an external site.  and https://pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html#torch.nn.MaxPool2dLinks to an external site. 

Your network should be:

Convolutional layer (with bias) with 32 5x5 filters, with zero-padding of 2
ReLU
Convolutional layer (with bias) with 16 3x3 filters, with zero-padding of 1
ReLU
MaxPool (filter size 2, stride 2)
Fully-connected layer (with bias) to compute scores for 3 classes
You should optimize your model using stochastic gradient descent with the given learning rate and momentum 0.9. You do not need to tune any hyperparameters, but should get an accuracy above 78% after one epoch of training. 

(b.) (7.5 points) Design and train a network that gets over 90% accuracy on the validation set within 5 epochs. You can play around with different architectures (e.g, increasing the depth , changing the number / size of filters), changing the optimizer (e.g., using Adam or RMSProp), adding data augmentation, etc.

In your report, describe what you did. Make sure to include your model architecture, optimizer and list all hyperparameters. Additionally, plot the training loss across the iterations (you can modify the given train() function to return the loss values)

 

(2.) Implementing and training a Vision Transformer. In this problem, we will implement a simple Vision Transformer, following the breakdown in the textbookLinks to an external site.. Specifically, you will be asked to implement 3 transformer methods: the tokenizer, self-attention, and tokenwise MLP. Each of these are fundamental building blocks of ViTs, which are then combined to make the complete architecture.

We have provided a ViT architecture according to pseudocode in the textbookLinks to an external site., that will rely on the three implementations above. Specifically, we have written a TransformerBlock that puts input tokens through self-attention and does tokenwise nonlinearity, with residual connections after both of these. We have also combined the Tokenizer, TransformerBlocks, and an output linear layer in order to make a complete classification ViT. The classifier also appends a classification token to each patch token, which is meant to act as a summary--the ViT only uses these tokens as inputs to the last linear layer in order to output a class prediction.

(a. ) (7.5 points) Implement the tokenizer. This will take in images and output patch tokens that are to be used in the rest of the model. Remember that this can be done with a convolutional layer, as specified hereLinks to an external site..

(b. ) (7.5 points) Implement single-headed self-attention, as specified hereLinks to an external site.. 

(c. ) (7.5 points) Implement the tokenwise MLP using a convolutional layer, as specified hereLinks to an external site.. Do not use nn.Linear for this.

(d. ) (5 points) Get the per-class accuracies of your open-ended CNN and the ViT. Do the CNN and ViT make similar errors? What categories tend to be more error-prone? Discuss your observations.

 

Part 2: Bias in Vision Models (60 points)
In this part of assignment, you will investigate biases in a vision model analysis problem.

Imagine that Princeton came to you for help recruiting its next incoming classes. Due to generous gifts from alumni, the school is expanding. In particular, it's going to expand its sports programs to allow more students on each team and new sports (like skiing). It's also expanding all its tech programs. And it's starting a hotel management school like Cornell's, beginning with an elite chef training program. The problem is that the school wants incoming students as talented as you are, but doesn't know which of its brilliant students is already most interested in skiing and other sports, electronics, and cooking.

The university knows that you're taking COS429, and they think you can help. They scraped thousands of images from the Instagram pages (all images marked “public”) of students from the past 5 years, and preprocessed this data set for you to analyze. They want you to identify characteristics of current students who do all these activities, so they can look for high school students with similar characteristics to recruit. But you have a sneaking suspicion that some biases are going to creep into this analysis. Your job in this assignment is to looks at the accuracy, precision and recall of models when identifying photos of people with objects, especially when sensitive characteristics like gender and race are taken into account. Then you should report your findings with an analysis of whether any of these biases are just or unjust, according to theories you learned in class (and which are defined for you on this [handout]).
More precisely, we're going to be using pre-trained features from a ResNet18 model trained on ImageNet to classify images in a dataset called  [COCO (Common Objects in Context)]Links to an external site..
i
i

(0.) Feature Extraction. You do not have to implement any code for this section. We have provided three files that are necessary to run the rest of the notebook: coco_simplified_features.npy, coco_simplified_indices.npy, and coco_simplified_labels.npz. These are ResNet features for a subset of the COCO validation dataset that includes annotations for sensitive features. We have also provided the code used to generate these features for reference, but you are not required to run it. The two things that are necessary to do for setup are:

Download the files and make them visible to your Colab session: coco_simplified_features.npyLinks to an external site., coco_simplified_indices.npyLinks to an external site., coco_simplified_labels.npzLinks to an external site..
Complete the annotations download agreement form hereLinks to an external site..
 

(1.) Baseline Models. For each of three categories, sports, appliances, and electronics you will 1.) implement a small 2-3 layer neural network to predict whether an image contains an object with that category label, and 2.) do error analysis over different subsets of the data. Specifically, each network will take ResNet features as input, and attempt to classify as either containing such an object or not. For error analysis:

On the validation set, compute the overall accuracy of the model as well as the precision and recall scores. Recompute this over four different subsets of the dataset -- images labelled as female, images labelled as male, images labelled as having dark skin and images having light skin.
Compute the recall for different kinds of objects in the category.
(a. ) (10 points) Do the above for sports.

(b. ) (10 points) Do the above for appliances.

(c. ) (10 points) Do the above for electronics.

 

(2.) Making a model more fair. Now that baselines have been implemented, we will look at strategies for making them more fair.

(a.) (7.5 points) Given what you just learned about the accuracy, precision and recall of these three models, would it be just for Princeton to recruit incoming students based on the predictions it makes? For each of the three models trained, use one of the theories of justice covered in class (Reparation, Neutrality, Fairness or Structural Change), to make your argument in about 200 words. To do this, identify at least 2 keywords in the definition of that theory on the handout, elaborate on what they mean, and make your argument using those keywords.

You should use at least 2 different theories of justice overall.

(b.) (22.5 points) In this section, you will choose one of the three models you trained before and modify it to be more fair.

When training models to be more fair, we can intervene in different stages of the machine learning pipeline. Here, we provide one example of an intervention for each stage:

Pre-processing algorithms intervene by adjusting the input data. One method of doing this might be to reweight different data points. For example, in class, we discussed the idea of classifying people as either on a crosswalk or not. If we notice that a baseline model performs worse on children, we might want to up weight data points corresponding to children, thus penalizing the model more whenever it mispredicts an image corresponding to a child.
In-processing algorithms intervene in the training of the model, for example, by adjusting the loss function. A simple way to do this is to add a term to your loss function that measures your desired criterion for fairness. In the example discussed in class, we wanted to ensure that the false negative rates were the same for adults and children, and so, we could add a loss term that corresponds to the ratio of the FNRs.
Post-processing algorithms use a trained (biased) model, and adjust the prediction boundary in different ways. For example, we could choose different thresholds for predicting that an adult is on a crosswalk vs. a child is on a crosswalk.

For one of the models above, choose one of these interventions and implement and analyse it. More details for each are given in the notebook.