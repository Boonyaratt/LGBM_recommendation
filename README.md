# Coupon recommendation ranking

Can purchase and redemption history bring relevant coupons into the first five offers a household sees?

Super AI Engineer · [Explore the notebook](notebooks/main.ipynb)

## The top five versus the top ten

On every candidate row for held-out queries from the final 20% of unique days, NDCG@5 was 0.7121 and NDCG@10 was 0.7432. The notebook’s 80/20 weighted blend was **0.7183** (cell 16). It purges seven days at the training boundary and downsamples negatives only for training.

## How it works

I ranked coupon offers for individual households using transaction, campaign and redemption records. Each row of the prepared ranking table represents a candidate offer for a query.

The main LightGBM ranker scores the offers already present for each query in features_forward_best_all4.csv. A separate TensorFlow Recommenders experiment maps a query and a coupon to compatible embeddings and constructs candidates from distinct coupon UPCs in the transaction table. These are separate experiments with different candidate sets.

```mermaid
flowchart TD
    n0["Household and offer history"]
    n1["Features per candidate offer"]
    n2["Group by query"]
    n3["LambdaMART ranking"]
    n4["Top offers"]
    n0 --> n1
    n1 --> n2
    n2 --> n3
    n3 --> n4
```

## Run the project

Provide the prepared feature CSV in /content for the main ranker. For the two-tower experiment, use the campaign, redemption and transaction tables referenced in its loading cells. Run each notebook independently. The candidate-preparation notebook illustrates an earlier feature table (features_all4.csv). The scored run used the separately prepared features_forward_best_all4.csv.

[Main notebook](notebooks/main.ipynb) · [Two tower](notebooks/two-tower.ipynb) · [Prepare candidates](notebooks/prepare-candidates.ipynb)

Archived source: `Model.ipynb`. Cell numbers refer to the saved notebook order.

## Sources

- [Candidate-feature project](https://github.com/Boonyaratt/LGBM_recommendation)
