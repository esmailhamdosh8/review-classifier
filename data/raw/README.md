# Put the dataset here

Download **IMDB Dataset of 50K Movie Reviews** from Kaggle:
https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

Unzip it and place the file here, keeping its name, so the path is:

    data/raw/IMDB Dataset.csv

The project reads that file as-is (it has columns `review` = text, with some HTML such as
`<br />` left in, and `sentiment` = `positive` or `negative`). Nothing needs to be edited by hand.

The dataset was assembled by Maas et al. (2011). If you publish your project, cite it:

> Maas, A.L., Daly, R.E., Pham, P.T., Huang, D., Ng, A.Y., Potts, C.
> *Learning Word Vectors for Sentiment Analysis.* Proceedings of the 49th Annual Meeting
> of the Association for Computational Linguistics (ACL 2011).
