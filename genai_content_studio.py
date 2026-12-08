from pathlib import Path
from time import perf_counter

import pandas as pd
import streamlit as st

from generate_content import generate_content

from create_presentation import create_powerpoint

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results"

st.set_page_config(

    page_title="Enterprise GenAI Content Studio",

    page_icon="🤖",

    layout="wide"
)

EXAMPLES = {

    "Marketing Copy": (

        "Product: Premium Tea. "
        "Feature: Natural aroma. "
        "Discount: 15%. "
        "Audience: Families. "
        "Market: Delhi."
    ),

    "Product Description": (

        "Product: Smart LED TV. "
        "Feature: 4K display. "
        "Price: INR 35000."
    ),

    "Business Report": (

        "Product: Organic Turmeric. "
        "Region: Delhi. "
        "Monthly sales: INR 450000. "
        "Year-on-year growth: 18%."
    ),

    "Code Generation": (

        "Write Python code to calculate revenue. "
        "Units sold: 250. "
        "Unit price: 120."
    ),

    "Presentation": (

        "Prepare three slides. "
        "Product: Inverter AC. "
        "Market: Mumbai. "
        "Revenue: INR 500000. "
        "Growth: 20%."
    ),

    "Personalized Communication": (

        "Customer: Customer 101. "
        "Segment: Repeat Customers. "
        "Product: Herbal Shampoo. "
        "Discount: 10%."
    )
}

st.title("Enterprise GenAI Content Studio")

st.caption(

    "Retail | FMCG | Consumer Durables | "
    "Fine-tuned Large Language Models"
)

st.info(

    "Generate business content using a pretrained "
    "or fine-tuned language model. "
    "Review all generated content before business use."
)

# Sidebar

st.sidebar.header("Generation Settings")

category = st.sidebar.selectbox(

    "Select Content Category",

    list(EXAMPLES.keys())
)

model_type = st.sidebar.radio(

    "Select LLM",

    ["Fine-tuned", "Pretrained"]
)

max_tokens = st.sidebar.slider(

    "Maximum Output Tokens",

    min_value=40,

    max_value=200,

    value=160,

    step=20
)

num_beams = st.sidebar.selectbox(

    "Beam Search Width",

    [1, 2, 3, 4],

    index=1
)

st.sidebar.markdown("---")

st.sidebar.write("Model: Google FLAN-T5 Small")

st.sidebar.write(
    "Technique: Supervised Fine-tuning"
)

st.sidebar.write("Execution: Local CPU")

tab1, tab2, tab3 = st.tabs([

    "Content Generation",

    "Model Comparison",

    "Model Performance"
])

# TAB 1: CONTENT GENERATION

with tab1:

    st.header("Generate Business Content")

    st.subheader(category)

    business_input = st.text_area(

        "Enter Business Information",

        value=EXAMPLES[category],

        height=180,

        key=f"input_{category}"
    )

    if st.button(

        "Generate Content",

        type="primary",

        key="generate_button"
    ):

        if not business_input.strip():

            st.warning(
                "Please enter business information."
            )

        else:

            try:

                with st.spinner(

                    "Generating content..."
                ):

                    start = perf_counter()

                    result = generate_content(

                        category=category,

                        business_input=business_input,

                        model_type=model_type,

                        max_new_tokens=max_tokens,

                        num_beams=num_beams
                    )

                    elapsed = (
                        perf_counter() - start
                    )

                st.session_state[
                    "generated_result"
                ] = {

                    "category": category,

                    "content": result,

                    "model": model_type,

                    "elapsed": elapsed
                }

            except Exception as error:

                st.error(str(error))

    saved_result = st.session_state.get(
        "generated_result"
    )

    if (

        saved_result

        and saved_result["category"] == category
    ):

        result = saved_result["content"]

        st.subheader("Generated Output")

        col1, col2, col3 = st.columns(3)

        col1.metric(

            "Selected Model",

            saved_result["model"]
        )

        col2.metric(

            "Word Count",

            len(result.split())
        )

        col3.metric(

            "Generation Time",

            f"{saved_result['elapsed']:.2f} sec"
        )

        if category == "Code Generation":

            st.code(

                result,

                language="python"
            )

            st.download_button(

                "Download Python Code",

                data=result,

                file_name=(
                    "generated_business_code.py"
                ),

                mime="text/plain"
            )

            st.caption(

                "Review generated code before "
                "executing it."
            )

        else:

            st.text_area(

                "Generated Content",

                value=result,

                height=250,

                disabled=True,

                key="generated_text"
            )

        st.download_button(

            "Download Content as Text",

            data=result,

            file_name="generated_content.txt",

            mime="text/plain"
        )

        if category == "Presentation":

            pptx_data = create_powerpoint(
                result
            )

            st.download_button(

                "Download PowerPoint",

                data=pptx_data,

                file_name=(
                    "generated_presentation.pptx"
                ),

                mime=(
                    "application/vnd.openxmlformats-"
                    "officedocument.presentationml."
                    "presentation"
                )
            )

# TAB 2: MODEL COMPARISON

with tab2:

    st.header(
        "Pretrained vs Fine-tuned Model"
    )

    st.write(

        "Generate responses using both models "
        "with identical business information."
    )

    comparison_input = st.text_area(

        "Business Information for Comparison",

        value=EXAMPLES[category],

        height=150,

        key=f"compare_{category}"
    )

    if st.button(

        "Compare Both Models",

        key="compare_button"
    ):

        if not comparison_input.strip():

            st.warning(
                "Enter business information."
            )

        else:

            try:

                with st.spinner(

                    "Generating both responses..."
                ):

                    pretrained_result = (
                        generate_content(

                            category,

                            comparison_input,

                            "Pretrained",

                            max_tokens,

                            num_beams
                        )
                    )

                    fine_tuned_result = (
                        generate_content(

                            category,

                            comparison_input,

                            "Fine-tuned",

                            max_tokens,

                            num_beams
                        )
                    )

                st.session_state[
                    "comparison_result"
                ] = {

                    "category": category,

                    "pretrained":
                        pretrained_result,

                    "fine_tuned":
                        fine_tuned_result
                }

            except Exception as error:

                st.error(str(error))

    comparison = st.session_state.get(
        "comparison_result"
    )

    if (

        comparison

        and comparison["category"] == category
    ):

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Pretrained Model")

            st.text_area(

                "Original Model Response",

                value=comparison["pretrained"],

                height=300,

                disabled=True,

                key="base_response"
            )

        with col2:

            st.subheader("Fine-tuned Model")

            st.text_area(

                "Fine-tuned Response",

                value=comparison["fine_tuned"],

                height=300,

                disabled=True,

                key="tuned_response"
            )

# TAB 3: MODEL PERFORMANCE

with tab3:

    st.header("Model Evaluation Dashboard")

    comparison_file = (

        RESULT_DIR / "model_comparison.csv"
    )

    category_file = (

        RESULT_DIR / "category_comparison.csv"
    )

    details_file = (

        RESULT_DIR / "evaluation_details.csv"
    )

    if comparison_file.exists():

        metrics = pd.read_csv(
            comparison_file
        )

        display_metrics = metrics.copy()

        quality_columns = [

            "rouge1",

            "rouge2",

            "rougeL",

            "numeric_consistency"
        ]

        display_metrics[quality_columns] = (

            display_metrics[quality_columns]
            * 100
        )

        st.subheader("Overall Model Performance")

        st.dataframe(

            display_metrics.round(2),

            hide_index=True,

            use_container_width=True
        )

        st.caption(

            "Quality scores are shown on a "
            "0-100 scale. Generation time "
            "is measured in seconds."
        )

        st.subheader("ROUGE Score Comparison")

        chart_data = display_metrics.set_index(

            "model"

        )[["rouge1", "rouge2", "rougeL"]]

        st.bar_chart(
            chart_data
        )

        st.subheader("Numeric Consistency")

        st.bar_chart(

            display_metrics.set_index(

                "model"

            )[["numeric_consistency"]]
        )

        st.subheader("Generation Time")

        st.bar_chart(

            metrics.set_index(

                "model"

            )[["generation_time_seconds"]]
        )

        if category_file.exists():

            st.subheader(
                "Category-wise Performance"
            )

            category_metrics = pd.read_csv(
                category_file
            )

            st.dataframe(

                category_metrics.round(3),

                hide_index=True,

                use_container_width=True
            )

        if details_file.exists():

            st.subheader(
                "Detailed Evaluation Results"
            )

            details = pd.read_csv(
                details_file
            )

            st.dataframe(

                details,

                hide_index=True,

                use_container_width=True
            )

            st.download_button(

                "Download Evaluation Report",

                data=details.to_csv(
                    index=False
                ),

                file_name=(
                    "evaluation_report.csv"
                ),

                mime="text/csv"
            )

    else:

        st.warning(

            "Evaluation results are not available. "
            "Run evaluate_model.py first."
        )

st.divider()

st.caption(

    "Enterprise GenAI Content Studio | "
    "Synthetic business data | "
    "Human review required"
)