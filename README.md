## Setup and data

This project uses Alpaca market data. Historical data is not included; download it using your own Alpaca account and API credentials.

1. Install the packages listed in `requirements.txt`.
2. Copy `.env.example` to `.env` and add your Alpaca API credentials. Keep `.env` private.
3. Set the symbol, date range, bar interval, and data feed in the project configuration.
4. Run `01_download_data` to save the data locally in `data/`.
5. Run notebooks `02_analysis`, `03_multi_asset_experiments`, and `04_dynamic_position_sizing` in order.

Results depend on the selected data feed, trading hours, and timezone.
