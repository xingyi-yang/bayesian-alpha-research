import matplotlib.pyplot as plt
import pandas as pd
from config.path import FIGURES_DIR


def plot_rolling_ic_by_feature_and_target(
    rolling_ic_df,
    feature_cols: list[str],
    target_cols: list[str],
    metric="rolling_ic_mean"
):
    rolling_ic_df["date"] = pd.to_datetime(
        rolling_ic_df["date"]
    )

    for feature in feature_cols:

        plt.figure(figsize=(14, 7))

        feature_df = (
            rolling_ic_df[
                rolling_ic_df["feature"] == feature
            ]
        )

        for target in target_cols:

            plot_df = (
                feature_df[
                    feature_df["target"] == target
                ]
                .sort_values("date")
            )

            plt.plot(
                plot_df["date"],
                plot_df[metric],
                label=target,
            )

        plt.axhline(
            y=0,
            linestyle="--",
        )

        plt.title(f"{feature} - {metric}")

        plt.xlabel("Date")

        plt.ylabel(metric)

        plt.legend()

        plt.tight_layout()

        plt.savefig(
            FIGURES_DIR/ f"{feature}_{metric}.png",
            bbox_inches="tight",
        )

        plt.show()

        plt.close()

def plot_cumulative_spread_by_feature(
        feature_cols: list[str],
        cumulative_spread,
        target_col: str,
):
    """
        Plot cumulative long-short spread return for each feature.
    """
    for feature in feature_cols:
        df = (
            cumulative_spread[
                (cumulative_spread["feature"] == feature)
                & (cumulative_spread["target"] == target_col)
                ]
            .sort_values("date")
            .copy()
        )

        plt.figure(figsize=(10, 5))

        plt.plot(
            df["date"],
            df["cumulative_spread_return"],
            label=feature,
        )

        plt.axhline(0, linestyle="--", linewidth=1)

        plt.title(f"Cumulative Long-Short Spread: {feature} ({target_col})")
        plt.xlabel("Date")
        plt.ylabel("Cumulative Spread Return")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            FIGURES_DIR / f"cumulative_spread_{feature}_{target_col}.png",
            bbox_inches="tight",
        )
        plt.show()

        plt.close()



