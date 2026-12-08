import random
from pathlib import Path
import pandas as pd

random.seed(42)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

categories = [
    "Marketing Copy",
    "Product Description",
    "Business Report",
    "Code Generation",
    "Presentation",
    "Personalized Communication"
]

products = [
    ("Premium Tea", "Natural aroma", 250),
    ("Organic Turmeric", "Rich colour", 120),
    ("Multigrain Biscuits", "Whole grains", 80),
    ("Smart LED TV", "4K display", 35000),
    ("Inverter AC", "Energy-saving technology", 42000),
    ("Herbal Shampoo", "Herbal ingredients", 199),
    ("Coffee", "Rich flavour", 299),
    ("Smartphone", "128 GB storage", 18000),
    ("Fruit Juice", "No added sugar", 110),
    ("Air Purifier", "HEPA filtration", 12000)
]

cities = [
    "Delhi", "Mumbai", "Bengaluru",
    "Chennai", "Hyderabad", "Pune",
    "Kolkata", "Ahmedabad"
]

segments = [
    "Young Professionals",
    "Premium Customers",
    "Families",
    "Repeat Customers",
    "New Customers"
]

def build_prompt(category, business_input):

    return (
        f"Generate {category} using only the following "
        f"business information: {business_input}"
    )


def create_record(category, record_id):

    product, feature, price = random.choice(products)
    city = random.choice(cities)
    segment = random.choice(segments)

    discount = random.choice([5, 10, 15, 20])
    sales = random.randint(100, 500) * 1000
    growth = random.randint(5, 25)

    customer = f"Customer {record_id:03d}"

    if category == "Marketing Copy":

        business_input = (
            f"Product: {product}. "
            f"Feature: {feature}. "
            f"Discount: {discount}%. "
            f"Audience: {segment}. "
            f"Market: {city}."
        )

        response = (
            f"Discover {product} and enjoy {feature}. "
            f"Special offer for {segment} in {city}: "
            f"save {discount}% on your purchase. "
            "Shop today!"
        )

    elif category == "Product Description":

        business_input = (
            f"Product: {product}. "
            f"Feature: {feature}. "
            f"Price: INR {price}."
        )

        response = (
            f"{product} features {feature}. "
            f"Available at INR {price}. "
            "Explore the product and make an "
            "informed purchase."
        )

    elif category == "Business Report":

        business_input = (
            f"Product: {product}. "
            f"Region: {city}. "
            f"Monthly sales: INR {sales}. "
            f"Year-on-year growth: {growth}%."
        )

        response = (
            f"Monthly Sales Report: {product}. "
            f"The {city} market recorded sales of "
            f"INR {sales}, representing "
            f"{growth}% year-on-year growth. "
            "Recommendation: review inventory "
            "availability and distribution performance."
        )

    elif category == "Code Generation":

        units = random.randint(10, 500)

        business_input = (
            f"Write Python code to calculate revenue. "
            f"Units sold: {units}. "
            f"Unit price: {price}."
        )

        response = (
            f"units = {units}\n"
            f"price = {price}\n"
            "revenue = units * price\n"
            "print(revenue)"
        )

    elif category == "Presentation":

        business_input = (
            f"Prepare three slides. "
            f"Product: {product}. "
            f"Market: {city}. "
            f"Revenue: INR {sales}. "
            f"Growth: {growth}%."
        )

        response = (
            f"Slide 1: Business Overview\n"
            f"- Product: {product}\n"
            f"- Market: {city}\n"
            f"Slide 2: Sales Performance\n"
            f"- Revenue: INR {sales}\n"
            f"- Growth: {growth}%\n"
            f"Slide 3: Recommendations\n"
            f"- Review stock availability\n"
            f"- Monitor regional sales"
        )

    else:

        business_input = (
            f"Customer: {customer}. "
            f"Segment: {segment}. "
            f"Product: {product}. "
            f"Discount: {discount}%."
        )

        response = (
            f"Dear {customer}, "
            f"As part of our {segment} campaign, "
            f"we are offering you {discount}% "
            f"off {product}. "
            "Thank you for shopping with us."
        )

    return {
        "category": category,
        "business_input": business_input,
        "instruction": build_prompt(
            category, business_input
        ),
        "response": response
    }


def main():

    records = []

    for category in categories:

        for record_id in range(100):

            record = create_record(
                category, record_id
            )

            records.append(record)

    df = pd.DataFrame(records)

    # Remove identical instructions to avoid leakage
    df = df.drop_duplicates(
        subset=["instruction"]
    )

    df = df.sample(
        frac=1, random_state=42
    ).reset_index(drop=True)

    train_parts = []
    validation_parts = []
    test_parts = []

    # Split each category separately
    for category in categories:

        group = df[
            df["category"] == category
        ]

        n = len(group)

        train_end = int(n * 0.80)
        validation_end = int(n * 0.90)

        train_parts.append(
            group.iloc[:train_end]
        )

        validation_parts.append(
            group.iloc[train_end:validation_end]
        )

        test_parts.append(
            group.iloc[validation_end:]
        )

    train = pd.concat(train_parts)
    validation = pd.concat(validation_parts)
    test = pd.concat(test_parts)

    df.to_csv(
        DATA_DIR / "business_content.csv",
        index=False
    )

    train.to_csv(
        DATA_DIR / "train.csv",
        index=False
    )

    validation.to_csv(
        DATA_DIR / "validation.csv",
        index=False
    )

    test.to_csv(
        DATA_DIR / "test.csv",
        index=False
    )

    print("Data generation completed.")
    print("Unique records:", len(df))
    print("Training records:", len(train))
    print("Validation records:", len(validation))
    print("Testing records:", len(test))

    print("\nCategory distribution:")
    print(df["category"].value_counts())

    print("\nData saved in:")
    print(DATA_DIR)


if __name__ == "__main__":
    main()