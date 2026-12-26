"""Step 1: load the hotel data, clean it and choose the predictors."""
import numpy as np
import pandas as pd

# Predictors that are fixed, or nearly always fixed, when the booking is made.
NUMERIC = ["lead_time", "arrival_date_day_of_month", "stays_in_weekend_nights",
           "stays_in_week_nights", "adults", "children", "babies",
           "is_repeated_guest", "previous_cancellations",
           "previous_bookings_not_canceled", "adr"]
CATEGORICAL = ["hotel", "arrival_date_month", "arrival_weekday", "meal",
               "market_segment", "distribution_channel", "reserved_room_type",
               "agent", "company", "customer_type"]

# Fields that can be filled in or changed after booking, so they may give the
# answer away. They are used only in one sensitivity test.
SUSPECT_NUMERIC = ["booking_changes", "days_in_waiting_list",
                   "required_car_parking_spaces", "total_of_special_requests"]
SUSPECT_CATEGORICAL = ["country", "assigned_room_type", "deposit_type"]

# Never used as predictors: reservation_status and reservation_status_date
# (they ARE the answer) and arrival_date_year (a future year is always new).


def load(path="data/hotels.csv.gz"):
    # "NULL" is a real category here (no agent / no company), so keep it.
    df = pd.read_csv(path, keep_default_na=False, na_values=["NA"])
    df["children"] = df["children"].fillna(0)          # 4 missing values
    df["arrival"] = pd.to_datetime(
        df.arrival_date_year.astype(str) + "-" + df.arrival_date_month + "-"
        + df.arrival_date_day_of_month.astype(str), format="%Y-%B-%d")
    df["booked"] = df.arrival - pd.to_timedelta(df.lead_time, unit="D")
    df["arrival_weekday"] = df.arrival.dt.day_name()
    # Remove impossible rows: no guests at all, or a negative/absurd price.
    guests = df.adults + df.children + df.babies
    df = df[(guests > 0) & (df.adr >= 0) & (df.adr < 5000)]
    return df.sort_values("arrival", kind="stable").reset_index(drop=True)


def twin_id(df, columns):
    """Bookings with identical predictor values get the same number."""
    return df.groupby(columns, sort=False, dropna=False).ngroup().to_numpy()
