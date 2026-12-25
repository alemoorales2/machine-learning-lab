# Machine Learning Lab

Three end-to-end machine learning projects from my Master's in Artificial Intelligence (UNIR, 2025-2026). Each one goes from raw data to conclusions, with every result visible in the notebook.

| Project | Problem | Techniques | Result |
|---|---|---|---|
| [**Image classification**](deep-learning-cifar10/cifar10_cnn.ipynb) | Recognise 10 classes in CIFAR-10 | CNNs, batch normalisation, dropout, data augmentation | **86.7%** test accuracy |
| [**Customer segmentation**](customer-segmentation/customer_segmentation.ipynb) | Segment 50,000 buyers of an e-commerce platform | RFM, K-Means, K-Prototypes, DBSCAN | Active segment spending **12 times** more |
| [**Dimensionality reduction**](dimensionality-reduction/dimensionality_reduction.ipynb) | Visualise and classify 10,000 text comments | PCA, t-SNE, LDA, Random Forest | **96.6%** accuracy with 2 components |

## Image classification

From a dense baseline to a regularised CNN that doubles its accuracy with half the parameters.

![Test accuracy of the four architectures](assets/cifar10-accuracy.png)

<p align="center"><img src="assets/cifar10-confusion-matrix.png" width="62%" alt="Confusion matrix of the final CNN on the CIFAR-10 test set"></p>

The notebook compares four architectures under the same split, and closes with precision and recall per class and a visual analysis of the predictions.

## Customer segmentation

852,000 transactions become three complementary views of the customer: what they buy, who they are and where they live.

- **Behaviour.** RFM variables with log and robust scaling, then K-Means with K chosen by silhouette and elbow.
- **Profile.** K-Prototypes adds age, tenure, gender, device and payment method in the same model.
- **Geography.** DBSCAN with haversine distance finds 25 zones across Indonesia, led by Java with 72% of customers.

![Choice of K with silhouette and elbow](assets/kmeans-selection.png)

## Dimensionality reduction

PCA and t-SNE side by side: how much structure survives in two dimensions, and when each projection is the right tool.

<p align="center"><img src="assets/tsne-projection.png" width="68%" alt="t-SNE projection of the comments, coloured by label"></p>

Two principal components keep 81.5% of the variance and 96.6% of the classification accuracy, against 97.4% with all the features. LDA then summarises the topics behind each label.

## Run it

```bash
git clone https://github.com/alemoorales2/machine-learning-lab.git
cd machine-learning-lab
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

| Project | Data |
|---|---|
| Image classification | Downloaded automatically by Keras |
| Customer segmentation | [Transactional E-commerce](https://www.kaggle.com/datasets/bytadit/transactional-ecommerce) (Kaggle), in `customer-segmentation/data/` |
| Dimensionality reduction | Course dataset, not redistributed. All outputs are saved in the notebook |

The notebooks are written in Spanish. Generative AI was used as support for writing and debugging code.

Code under the [MIT License](LICENSE).
