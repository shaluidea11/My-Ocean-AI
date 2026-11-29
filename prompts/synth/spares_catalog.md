# Spare Parts Catalogue Synthesis Brief

Generate a deterministic catalogue with exactly 100 unique rows and the fields
part_no, description, category, unit_price, lead_time_days, and supplier. Use
five categories with twenty entries each. Prices are USD. Lead times are
business-day estimates, not on-hand quantities. Use only Northstar Marine Supply
and Bluewater Components. The script fixes the random seed so every rerun
produces the same catalogue. Do not add a quantity-on-hand field.