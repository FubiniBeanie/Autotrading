# This file is just a compliation of the code snippets from the 02_analysis.ipynb notebook
#We will use this file to run the analysis and generate the plots

"""Reusable functions for the weekly-reference trading experiment."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# Data preparation and thresholds
# ---------------------------------------------------------------------

def prepare_data(data, start, end, *, symbol, split_events):
    """Calculate split-aware previous-week references; retain raw prices."""
    prices = data.copy().sort_index()

    if prices.empty:
        raise ValueError("Data is empty.")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("Data must have a DatetimeIndex.")
    if prices.index.tz is None:
        raise ValueError("Timestamps must be timezone-aware.")
    if prices.index.has_duplicates:
        raise ValueError("Resolve duplicate timestamps first.")

    prices = prices.tz_convert("America/New_York")

    values = prices[["open", "close"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Prices must be finite and positive.")

    # Select this asset's events from the normalized split table.
    events = split_events.loc[
        split_events["symbol"] == symbol
    ].sort_values("effective_date")

    if events["event_id"].duplicated().any():
        raise ValueError(f"{symbol}: duplicate split event IDs.")

    # A_t = product of split factors effective by timestamp t.
    # For our daytime data, the ex-date's bars use post-split units.
    split_factor = pd.Series(1.0, index=prices.index)

    for event in events.itertuples(index=False):
        factor = float(event.factor)

        if not np.isfinite(factor) or factor <= 0:
            raise ValueError(f"{symbol}: invalid split factor.")

        effective_time = pd.Timestamp(
            event.effective_date
        ).tz_localize("America/New_York")

        split_factor.loc[
            split_factor.index >= effective_time
        ] *= factor

    if (
        not np.isfinite(split_factor.to_numpy()).all()
        or (split_factor <= 0).any()
    ):
        raise ValueError(f"{symbol}: invalid cumulative split factors.")

    # Put closes into a common share unit for averaging.
    # This temporary series does not replace the raw close column.
    comparable_close = prices["close"] * split_factor

    weekly_mean = comparable_close.resample(
        "W-MON", closed="left", label="left"
    ).mean()

    reference = weekly_mean.shift(1)

    # Preserve the original treatment of initial history.
    reference.iloc[:2] = np.nan

    # Convert the previous-week mean into each bar's actual share units.
    prices["R"] = (
        reference.reindex(prices.index, method="ffill") / split_factor
    )

    def local_timestamp(value):
        timestamp = pd.Timestamp(value)
        if timestamp.tzinfo is None:
            return timestamp.tz_localize("America/New_York")
        return timestamp.tz_convert("America/New_York")

    start = local_timestamp(start)
    end = local_timestamp(end)

    if start >= end:
        raise ValueError("start must be earlier than end.")

    selected = prices.loc[
        (prices.index >= start) & (prices.index < end)
    ].copy()

    if selected.empty:
        raise ValueError("No observations in the selected period.")

    values = selected[["open", "close", "R"]].to_numpy(dtype=float)

    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(
            "Invalid reference or insufficient previous-week history."
        )

    return selected

def load_split_events(path):
    """Load forward/reverse splits from our saved Alpaca response."""
    import json

    with open(path, "r", encoding="utf-8") as file:
        saved = json.load(file)

    rows = []

    for page in saved["pages"]:
        actions = page.get("corporate_actions", {})

        for event_type in ("forward_splits", "reverse_splits"):
            for event in actions.get(event_type, []):
                old_shares = float(event["old_rate"])
                new_shares = float(event["new_rate"])

                if (
                    not np.isfinite([old_shares, new_shares]).all()
                    or old_shares <= 0
                    or new_shares <= 0
                ):
                    raise ValueError(
                        f"Invalid split ratio for event {event['id']}"
                    )

                rows.append({
                    "event_id": event["id"],
                    "symbol": event["symbol"],
                    "event_type": event_type,
                    "effective_date": pd.Timestamp(
                        event["ex_date"]
                    ).date(),
                    "old_shares": old_shares,
                    "new_shares": new_shares,
                    "factor": new_shares / old_shares,
                })

    columns = [
        "event_id", "symbol", "event_type", "effective_date",
        "old_shares", "new_shares", "factor",
    ]
    splits = pd.DataFrame(rows, columns=columns)

    # Identical records may be safely deduplicated; conflicts need review.
    splits = splits.drop_duplicates()

    if splits["event_id"].duplicated().any():
        raise ValueError("Conflicting records share the same split event ID.")

    return splits.sort_values(
        ["effective_date", "symbol"]
    ).reset_index(drop=True)

def calculate_thresholds(data, alpha, beta):
    """Calculate U = R * exp(alpha) and L = R * exp(-beta)."""
    if not np.isfinite([alpha, beta]).all() or alpha <= 0 or beta <= 0:
        raise ValueError("alpha and beta must be finite and positive.")

    output = data.copy()
    output["U"] = output["R"] * np.exp(alpha)
    output["L"] = output["R"] * np.exp(-beta)
    return output


# ---------------------------------------------------------------------
# Position sizing and candidate selection
# ---------------------------------------------------------------------

def size_position(symbol, price, cash, trade_quantities, cost_rate=0.0):
    """Buy a whole-share quantity, or zero if unaffordable."""
    quantity = int(np.floor(trade_quantities[symbol]))
    total_cost = quantity * price * (1 + cost_rate)

    return quantity if quantity > 0 and total_cost <= cash else 0

def size_position_fraction(
    symbol,
    price,
    cash,
    trade_quantities=None,
    cost_rate=0.0,
    *,
    allocation_fraction,
):
    """
    Calculate a whole-share purchase using a fraction of available cash.

    Intended for purchases while the portfolio holds only cash.

    symbol and trade_quantities preserve compatibility with the existing
    selector/simulator interface. Fixed trade quantities are not used.

    The allocation budget includes the modeled transaction cost.
    """
    price = float(price)
    cash = float(cash)
    cost_rate = float(cost_rate)
    allocation_fraction = float(allocation_fraction)

    if not np.isfinite(price) or price <= 0:
        raise ValueError("price must be finite and positive.")

    if not np.isfinite(cash) or cash < 0:
        raise ValueError("cash must be finite and nonnegative.")

    if not np.isfinite(cost_rate) or not 0 <= cost_rate < 1:
        raise ValueError("cost_rate must satisfy 0 <= cost_rate < 1.")

    if (
        not np.isfinite(allocation_fraction)
        or not 0 < allocation_fraction <= 1
    ):
        raise ValueError(
            "allocation_fraction must satisfy 0 < allocation_fraction <= 1."
        )

    # Maximum amount allocated to this purchase, including costs.
    budget = allocation_fraction * cash

    # Purchase price plus proportional cost for one share.
    cost_per_share = price * (1 + cost_rate)

    # Whole shares only. Zero means we cannot afford a share
    # within the chosen allocation budget.
    quantity = int(np.floor(budget / cost_per_share))

    # Protect against floating-point rounding at the budget boundary.
    gross = quantity * price
    total_cost = gross + gross * cost_rate

    if quantity > 0 and total_cost > budget:
        quantity -= 1

    return quantity

def choose_stock(
    current_bars,
    cash,
    trade_quantities,
    cost_rate=0.0,
    sizer=size_position,
):
    """Choose the affordable asset furthest below its lower threshold."""
    candidates = []

    for symbol, row in current_bars.items():
        price = float(row["close"])
        lower = float(row["L"])

        if not np.isfinite([price, lower]).all():
            continue
        if price <= 0 or lower <= 0:
            continue

        quantity = sizer(
            symbol, price, cash, trade_quantities, cost_rate
        )

        if price <= lower and quantity > 0:
            score = np.log(lower / price)
            candidates.append((symbol, score))

    if not candidates:
        return None

    # Highest score wins; alphabetical order breaks ties.
    candidates.sort(key=lambda item: (-item[1], item[0]))
    return candidates[0][0]


def choose_alphabetically(
    current_bars,
    cash,
    trade_quantities,
    cost_rate=0.0,
    sizer=size_position,
):
    """Alternative rule: choose the first eligible symbol alphabetically."""
    for symbol in sorted(current_bars):
        row = current_bars[symbol]
        price = float(row["close"])
        lower = float(row["L"])

        if not np.isfinite([price, lower]).all():
            continue
        if price <= 0 or lower <= 0:
            continue

        quantity = sizer(
            symbol, price, cash, trade_quantities, cost_rate
        )

        if price <= lower and quantity > 0:
            return symbol

    return None


SELECTION_METHODS = {
    "furthest_below": choose_stock,
    "alphabetical": choose_alphabetically,
}


# ---------------------------------------------------------------------
# Portfolio simulation
# ---------------------------------------------------------------------

def simulate_switching(
    prepared_data,
    trade_quantities=None,
    initial_symbol="SPY",
    initial_cash=500.0,
    cost_rate=0.0,
    selector=choose_stock,
    sizer=size_position,
    *,
    split_events,
    initial_shares=None,
):
    """
    Hold at most one asset at a time, with cash allowed.

    Signals use completed closes. Orders execute at the next consecutive
    shared minute's open within the same local calendar day.

    Splits update actual holdings, intended purchase quantities, and
    benchmark holdings before orders or valuation.

    Fractional holdings created by splits are retained and can be sold.
    This approximates fractional entitlements; cash-in-lieu is not modeled.
    New purchases must use whole shares.

    References and thresholds must already be split-aware.
    """
    if not prepared_data:
        raise ValueError("No datasets supplied.")

    if not np.isfinite(initial_cash) or initial_cash < 0:
        raise ValueError("Initial cash must be finite and nonnegative.")

    if not np.isfinite(cost_rate) or not 0 <= cost_rate < 1:
        raise ValueError("Require 0 <= cost_rate < 1.")

    symbols = sorted(prepared_data)

    if initial_symbol is not None and initial_symbol not in symbols:
        raise ValueError("Initial symbol is missing from prepared_data.")

    frames = {}
        # Work on a private copy so a simulation cannot modify its inputs.
    # Dynamic sizing does not need fixed purchase quantities.
    trade_quantities = (
        {} if trade_quantities is None else dict(trade_quantities)
    )

    if sizer is size_position:
        missing = [
            symbol for symbol in symbols
            if symbol not in trade_quantities
        ]

        if missing:
            raise ValueError(
                f"Fixed sizing requires quantities for: {missing}"
            )
        
    for symbol in symbols:
        # Validate fixed targets only when supplied.
        if symbol in trade_quantities:
            quantity = trade_quantities[symbol]

            if (
                not np.isfinite(quantity)
                or quantity <= 0
                or quantity != int(quantity)
            ):
                raise ValueError(
                    f"{symbol}: fixed quantity must be a positive integer."
                )

        frame = prepared_data[symbol].copy().sort_index()

        if frame.empty:
            raise ValueError(f"{symbol}: empty dataset.")

        if not isinstance(frame.index, pd.DatetimeIndex):
            raise ValueError(f"{symbol}: expected a DatetimeIndex.")

        if frame.index.tz is None or frame.index.has_duplicates:
            raise ValueError(
                f"{symbol}: require unique, timezone-aware timestamps."
            )

        frame = frame.tz_convert("America/New_York")
        values = frame[["open", "close", "L", "U"]].to_numpy(dtype=float)

        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"{symbol}: invalid prices or thresholds.")

        if (frame["L"] >= frame["U"]).any():
            raise ValueError(f"{symbol}: L must be below U.")

        frames[symbol] = frame

    # Retain only timestamps available for every selected asset.
    common_times = frames[symbols[0]].index

    for symbol in symbols[1:]:
        common_times = common_times.intersection(frames[symbol].index)

    common_times = common_times.sort_values()

    if common_times.empty:
        raise ValueError("No shared timestamps.")

    excluded_rows = {
        symbol: len(frame) - len(common_times)
        for symbol, frame in frames.items()
    }

    records = {
        symbol: frame.loc[common_times].to_dict("records")
        for symbol, frame in frames.items()
    }

        # Preserve old notebooks:
    # when initial_shares is omitted, infer it from the fixed targets.
    if initial_shares is None:
        if initial_symbol is None:
            initial_shares = 0
        elif initial_symbol in trade_quantities:
            initial_shares = trade_quantities[initial_symbol]
        else:
            raise ValueError(
                "Specify initial_shares when starting with an asset "
                "and no fixed trade quantities."
            )

    if (
        not np.isfinite(initial_shares)
        or initial_shares < 0
        or initial_shares != int(initial_shares)
    ):
        raise ValueError(
            "initial_shares must be a nonnegative integer."
        )

    if initial_symbol is None and initial_shares != 0:
        raise ValueError(
            "Starting in cash requires initial_shares=0."
        )

    if initial_symbol is not None and initial_shares <= 0:
        raise ValueError(
            "Starting with an asset requires initial_shares > 0."
        )

    held_symbol = initial_symbol
    shares = int(initial_shares)
    cash = float(initial_cash)
    cash = float(initial_cash)

    benchmark_shares = shares
    initial_value = cash

    if initial_symbol is not None:
        initial_value += (
            benchmark_shares * records[initial_symbol][0]["open"]
        )

    if initial_value <= 0:
        raise ValueError("Starting portfolio value must be positive.")

    # Private copy: split updates must not change notebook settings.
        trade_quantities = {
        symbol: float(quantity)
        for symbol, quantity in trade_quantities.items()
        if symbol in symbols
    }

    # Initial quantities use the first bar's actual share units.
    # Events on/before that date have already occurred at initialization.
    first_date = common_times[0].date()
    last_date = common_times[-1].date()

    events = split_events.loc[
        split_events["symbol"].isin(symbols)
        & (split_events["effective_date"] > first_date)
        & (split_events["effective_date"] <= last_date)
    ].sort_values(["effective_date", "symbol"]).copy()

    if events["event_id"].duplicated().any():
        raise ValueError("Duplicate split event IDs.")

    factors = events["factor"].to_numpy(dtype=float)

    if not np.isfinite(factors).all() or (factors <= 0).any():
        raise ValueError("Split factors must be finite and positive.")

    event_records = events.to_dict("records")
    next_event = 0
    split_log = []

    pending = None
    previous_time = None
    skipped_buys = 0
    canceled_orders = 0
    trades = []
    history = []

    for i, timestamp in enumerate(common_times):
        current_bars = {
            symbol: records[symbol][i]
            for symbol in symbols
        }

        # 1. Apply newly effective splits before orders or valuation.
        while (
            next_event < len(event_records)
            and event_records[next_event]["effective_date"]
            <= timestamp.date()
        ):
            event = event_records[next_event]
            symbol = event["symbol"]
            factor = float(event["factor"])

            shares_before = shares if held_symbol == symbol else 0.0
            target_before = trade_quantities.get(symbol)

            if held_symbol == symbol:
                shares *= factor

            if initial_symbol == symbol:
                benchmark_shares *= factor

            # Preserve equivalent intended exposure across the split.
            # The sizing function rounds down for new purchases.
            # Fixed sizing: adjust the future purchase target.
            # Dynamic sizing: the next purchase uses cash and price,
            # so there is no fixed target to adjust.
            if target_before is not None:
                trade_quantities[symbol] *= factor

            # Backtest policy: cancel pending orders for the split asset.
            if pending is not None and pending[1] == symbol:
                canceled_orders += 1
                pending = None

            split_log.append({
                "event_id": event["event_id"],
                "symbol": symbol,
                "effective_date": event["effective_date"],
                "applied_at": timestamp,
                "factor": factor,
                "shares_before": shares_before,
                "shares_after": (
                    shares if held_symbol == symbol else 0.0
                ),
                "purchase_target_before": target_before,
                "purchase_target_after": trade_quantities.get(symbol),
            })

            next_event += 1

        consecutive = (
            previous_time is not None
            and timestamp.date() == previous_time.date()
            and timestamp - previous_time == pd.Timedelta(minutes=1)
        )

        if pending is not None and not consecutive:
            canceled_orders += 1
            pending = None

        # 2. Execute the previous minute's order.
        if pending is not None:
            action, symbol = pending
            price = float(current_bars[symbol]["open"])
            quantity = 0
            fee = 0.0

            if action == "SELL":
                # Sell actual holdings, including split-created fractions.
                quantity = shares
                gross = quantity * price
                fee = gross * cost_rate

                cash += gross - fee
                held_symbol = None
                shares = 0

            elif action == "BUY":
                quantity = sizer(
                    symbol, price, cash, trade_quantities, cost_rate
                )

                if (
                    not np.isfinite(quantity)
                    or quantity < 0
                    or quantity != int(quantity)
                ):
                    raise ValueError(
                        "Sizing function must return a nonnegative integer."
                    )

                quantity = int(quantity)
                gross = quantity * price
                fee = gross * cost_rate

                if quantity > 0 and gross + fee <= cash:
                    cash -= gross + fee
                    held_symbol = symbol
                    shares = quantity
                else:
                    skipped_buys += 1
                    quantity = 0

            if quantity > 0:
                trades.append({
                    "time": timestamp,
                    "symbol": symbol,
                    "action": action,
                    "quantity": quantity,
                    "price": price,
                    "cost": fee,
                    "cash_after": cash,
                })

        pending = None

        # 3. Value the strategy and benchmark at current closing prices.
        position_value = 0.0

        if held_symbol is not None:
            position_value = (
                shares * float(current_bars[held_symbol]["close"])
            )

        benchmark = float(initial_cash)

        if initial_symbol is not None:
            benchmark += (
                benchmark_shares
                * float(current_bars[initial_symbol]["close"])
            )

        history.append({
            "time": timestamp,
            "held_symbol": held_symbol or "CASH",
            "shares": shares,
            "cash": cash,
            "strategy": cash + position_value,
            "buy_and_hold": benchmark,
        })

        # 4. Generate the next order from completed closing prices.
        if held_symbol is not None:
            row = current_bars[held_symbol]

            if row["close"] >= row["U"]:
                pending = ("SELL", held_symbol)

        else:
            selected = selector(
                current_bars,
                cash,
                trade_quantities,
                cost_rate,
                sizer=sizer,
            )

            if selected is not None:
                if selected not in current_bars:
                    raise ValueError("Selector returned an unknown symbol.")

                pending = ("BUY", selected)

        previous_time = timestamp

    if pending is not None:
        canceled_orders += 1

    results = pd.DataFrame(history).set_index("time")
    results["difference"] = (
        results["strategy"] - results["buy_and_hold"]
    )

    trade_log = pd.DataFrame(
        trades,
        columns=[
            "time", "symbol", "action", "quantity",
            "price", "cost", "cash_after",
        ],
    )

    split_log = pd.DataFrame(
        split_log,
        columns=[
            "event_id", "symbol", "effective_date", "applied_at",
            "factor", "shares_before", "shares_after",
            "purchase_target_before", "purchase_target_after",
        ],
    )

    values = results[["strategy", "buy_and_hold"]]
    peaks = values.cummax().clip(lower=initial_value)

    summary = pd.DataFrame({
        "initial_value": initial_value,
        "final_value": values.iloc[-1],
        "change_dollars": values.iloc[-1] - initial_value,
        "return_percent": 100 * (values.iloc[-1] / initial_value - 1),
        "max_drawdown_percent": 100 * (1 - values / peaks).max(),
    })

    diagnostics = {
        "summary": summary,
        "transactions": len(trade_log),
        "skipped_buy_attempts": skipped_buys,
        "canceled_orders": canceled_orders,
        "excluded_rows": excluded_rows,
        "total_costs": float(trade_log["cost"].sum()),
        "final_symbol": held_symbol,
        "final_shares": shares,
        "final_cash": cash,
        "split_log": split_log,
        "final_trade_quantities": trade_quantities.copy(),
    }

    return results, trade_log, diagnostics


# ---------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------

def plot_switching_results(prepared_data, results, trades):
    """Plot each asset, portfolio performance, and the asset held."""
    symbols = sorted(prepared_data)
    n_assets = len(symbols)

    fig, axes = plt.subplots(
        n_assets + 3,
        1,
        figsize=(15, 3 * (n_assets + 3)),
        sharex=True,
    )

    for ax, symbol in zip(axes[:n_assets], symbols):
        data = prepared_data[symbol].loc[results.index]

        ax.plot(
            data.index, data["close"],
            color="steelblue", linewidth=0.8,
            label=f"{symbol} close",
        )

        for column, color, label in [
            ("R", "orange", "Previous-week mean"),
            ("U", "red", "Sell threshold"),
            ("L", "green", "Buy threshold"),
        ]:
            ax.step(
                data.index, data[column],
                where="post",
                color=color,
                linestyle="-" if column == "R" else "--",
                linewidth=1,
                label=label,
            )

        ax.fill_between(
            data.index, data["L"], data["U"],
            step="post", color="gray", alpha=0.12,
        )

        for action, marker, color in [
            ("BUY", "^", "green"),
            ("SELL", "v", "red"),
        ]:
            selected = trades.loc[
                (trades["symbol"] == symbol)
                & (trades["action"] == action)
            ]

            ax.scatter(
                selected["time"], selected["price"],
                marker=marker, color=color,
                s=35, zorder=5, label=f"{action} execution",
            )

        ax.set_ylabel(f"{symbol} price ($)")
        ax.legend(ncol=3, fontsize=8)

    value_ax = axes[n_assets]
    value_ax.plot(
        results.index, results["strategy"],
        label="Switching strategy",
    )
    value_ax.plot(
        results.index, results["buy_and_hold"],
        color="orange", label="Hold initial portfolio",
    )
    value_ax.set_ylabel("Portfolio value ($)")
    value_ax.legend()

    difference_ax = axes[n_assets + 1]
    difference_ax.plot(
        results.index, results["difference"], color="purple"
    )
    difference_ax.axhline(0, color="black", linewidth=1)
    difference_ax.set_ylabel("Strategy − hold ($)")

    holding_ax = axes[n_assets + 2]
    state_labels = ["CASH"] + symbols
    state_codes = {
        label: number for number, label in enumerate(state_labels)
    }

    holding_ax.step(
        results.index,
        results["held_symbol"].map(state_codes),
        where="post", color="teal", linewidth=1,
    )
    holding_ax.set_yticks(range(len(state_labels)))
    holding_ax.set_yticklabels(state_labels)
    holding_ax.set_ylim(-0.3, len(state_labels) - 0.7)
    holding_ax.set_ylabel("Asset held")
    holding_ax.set_xlabel("Date")

    for ax in axes:
        ax.grid(alpha=0.25)

    fig.suptitle(
        " / ".join(symbols) + " — weekly reference switching strategy",
        fontsize=14,
    )
    fig.autofmt_xdate()
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    plt.show()

    return fig, axes
