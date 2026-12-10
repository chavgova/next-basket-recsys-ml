from enum import StrEnum

import polars as pl

WORKBOOK_COLUMNS = {
    "Invoice": "invoice_id",
    "StockCode": "product_id",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_timestamp",
    "Price": "unit_price",
    "Customer ID": "customer_id",
    "Country": "country",
}
WORKSHEETS = ("Year 2009-2010", "Year 2010-2011")
BUSINESS_COLUMNS = tuple(WORKBOOK_COLUMNS.values())
ID_COLUMNS = ("invoice_id", "product_id", "customer_id")
SOURCE_PAGE = "https://archive.ics.uci.edu/dataset/502/online+retail"
SOURCE_ARCHIVE = "https://archive.ics.uci.edu/static/public/502/online%2Bretail%2Bii.zip"
TIMESTAMP_CONVENTION = "Naive workbook wall time; no UTC conversion"
TIMESTAMP_DTYPE = pl.Datetime("us")
EVENT_KEY = ("customer_id", "event_timestamp")

RAW_SCHEMA = pl.Schema(
    {
        "invoice_id": pl.String(),
        "product_id": pl.String(),
        "description": pl.String(),
        "quantity": pl.Int64(),
        "invoice_timestamp": TIMESTAMP_DTYPE,
        "unit_price": pl.Float64(),
        "customer_id": pl.String(),
        "country": pl.String(),
        "source_sheet": pl.String(),
        "source_row": pl.UInt32(),
    }
)


class Split(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"
