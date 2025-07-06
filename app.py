import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Streamlit App Setup
st.set_page_config(page_title="Crop & Fertilizer Recommendation", page_icon="🌾", layout="wide")

# CSS Theme
st.markdown("""
    <style>
    /* Main background */
    [data-testid="stAppViewContainer"] > div:first-child {
        background: linear-gradient(to bottom right, #E8F5E9, #F5F6E1) !important;
    }
    .stApp {
        background: linear-gradient(to bottom right, #E8F5E9, #F5F6E1) !important;
    }
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #43A047;
        color: #FFFFFF;
        border-right: 2px solid #2E7D32;
    }
    /* Header styling */
    h1 {
        color: #1B5E20;
        font-family: 'Georgia', serif;
        text-shadow: 1px 1px 2px #A5D6A7;
    }
    h2 {
        color: #388E3C;
        font-family: 'Arial', sans-serif;
    }
    /* Input labels */
    .stTextInput label, .stNumberInput label, .stSelectbox label {
        color: #5D4037;
        font-weight: bold;
        font-family: 'Verdana', sans-serif;
    }
    /* Button styling */
    .stButton>button {
        background-color: #66BB6A;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 20px;
        box-shadow: 2px 2px 4px rgba(0, 0, 0, 0.2);
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #4CAF50;
        box-shadow: 4px 4px 8px rgba(0, 0, 0, 0.3);
    }
    /* Success/Error message */
    div[data-testid="stMarkdownContainer"] > .stSuccess {
        background-color: #DCEDC8;
        color: #1B5E20;
        border: 2px dashed #81C784;
        border-radius: 8px;
        padding: 10px;
    }
    div[data-testid="stMarkdownContainer"] > .stError {
        background-color: #FFCDD2;
        color: #B71C1C;
        border: 2px dashed #EF5350;
        border-radius: 8px;
        padding: 10px;
    }
    /* Input boxes */
    .stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"] {
        background-color: #FFFDE7;
        border: 1px solid #AED581;
        border-radius: 5px;
    }
    /* Ensure content area is transparent */
    [data-testid="stVerticalBlock"] {
        background: transparent !important;
    }
    </style>
""", unsafe_allow_html=True)

# Session State for Login
if 'users' not in st.session_state:
    st.session_state.users = {"admin": "123"}
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False

# Sidebar Navigation
st.sidebar.header("Navigation")
if not st.session_state.logged_in:
    page = st.sidebar.radio("Go to", ["Login", "Sign Up"])
else:
    page = st.sidebar.radio("Go to", ["Home", "Logout"])

# Login Page
if page == "Login" and not st.session_state.logged_in:
    st.title("🌾 Login to Your Account")
    st.markdown("Enter your credentials below to access the recommendation system.", unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])
    with col1:
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        
        if st.button("Login"):
            if username in st.session_state.users and st.session_state.users[username] == password:
                st.success("Login successful! Welcome, {}".format(username))
                st.session_state.logged_in = True
                st.rerun()
            else:
                st.error("Invalid username or password!")
    
    st.markdown("New user? Switch to **Sign Up** from the sidebar.", unsafe_allow_html=True)

# Sign Up Page
elif page == "Sign Up" and not st.session_state.logged_in:
    st.title("🌾 Sign Up for an Account")
    st.markdown("Create a new account to start using the recommendation system.", unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])
    with col1:
        new_username = st.text_input("New Username")
        new_password = st.text_input("New Password", type="password")
        confirm_password = st.text_input("Confirm Password", type="password")
        
        if st.button("Sign Up"):
            if new_username in st.session_state.users:
                st.error("Username already exists! Try a different one.")
            elif new_password != confirm_password:
                st.error("Passwords do not match!")
            elif not new_username or not new_password:
                st.error("Please fill in all fields!")
            else:
                st.session_state.users[new_username] = new_password
                st.success("Sign up successful! Please go to Login page.")
    
    st.markdown("Already have an account? Switch to **Login** from the sidebar.", unsafe_allow_html=True)

# Logout
elif page == "Logout" and st.session_state.logged_in:
    st.session_state.logged_in = False
    st.success("Logged out successfully!")
    st.rerun()

# Main App
elif page == "Home" and st.session_state.logged_in:
    # Load the pre-trained models and scalers
    crop_model = joblib.load('crop_recommendation_model.pkl')
    fert_model = joblib.load('fertilizer_recommendation_model.pkl')
    scaler_crop = joblib.load('scaler_crop.pkl')
    scaler_fert = joblib.load('scaler.pkl')

    # Crop Dictionary
    crop_dict = {
        'rice': 0, 'maize': 1, 'chickpea': 2, 'kidneybeans': 3, 'mungbean': 4,
        'blackgram': 5, 'lentil': 6, 'pomegranate': 7, 'banana': 8, 'mango': 9,
        'grapes': 10, 'watermelon': 11, 'muskmelon': 12, 'apple': 13, 'orange': 14,
        'papaya': 15, 'coconut': 16, 'cotton': 17, 'jute': 18, 'coffee': 19
    }

    # Crop Recommendation Function
    def recommend_crop(N, P, K, temperature, humidity, ph, rainfall):
        try:
            # Prepare input
            inputs = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
            columns = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
            inputs_df = pd.DataFrame(inputs, columns=columns)
            
            # Scale input
            inputs_scaled = scaler_crop.transform(inputs_df)
            
            # Predict
            prediction = crop_model.predict(inputs_scaled)
            predicted_crop = str(prediction[0])
            
            # Check if valid crop
            if predicted_crop in crop_dict:
                return predicted_crop
            return 'Unknown'
        except Exception as e:
            return f'Error: {str(e)}'

    # Fertilizer Recommendation Function
    def recommend_fertilizer(Temperature, Humidity, Moisture, Soil_Type, Crop_Type, Nitrogen, Potassium, Phosphorous):
        try:
            features = np.array([[Temperature, Humidity, Moisture, Soil_Type, Crop_Type, Nitrogen, Potassium, Phosphorous]])
            transformed_features = scaler_fert.transform(features)
            prediction = fert_model.predict(transformed_features)
            predicted_fertilizer = int(prediction[0])  # Numeric prediction
            
            fert_dict = {1: 'Urea', 2: 'DAP', 3: '14-35-14', 4: '28-28', 5: '17-17-17', 6: '20-20', 7: '10-26-26'}
            fertilizer = fert_dict.get(predicted_fertilizer, 'Unknown')
            
            fertilizer_details = {
                'Urea': {
                    'full_name': 'Urea (Carbamide)',
                    'npk': '46-0-0',
                    'explanation': 'High-nitrogen fertilizer (46% Nitrogen). Used for crops needing nitrogen boost, like Paddy, Wheat, and Cotton. Promotes leaf and stem growth.'
                },
                'DAP': {
                    'full_name': 'Diammonium Phosphate',
                    'npk': '18-46-0',
                    'explanation': 'Rich in Phosphorus (46%) and Nitrogen (18%). Ideal for root development and early growth. Suits crops like Sugarcane, Ground Nuts, and Pulses.'
                },
                '14-35-14': {
                    'full_name': 'NPK 14-35-14',
                    'npk': '14-35-14',
                    'explanation': 'Balanced fertilizer with Nitrogen (14%), Phosphorus (35%), and Potassium (14%). Supports flowering and fruiting. Great for Cotton, Sugarcane, and Oil seeds.'
                },
                '28-28': {
                    'full_name': 'NPK 28-28-0',
                    'npk': '28-28-0',
                    'explanation': 'Equal Nitrogen and Phosphorus (28% each), no Potassium. Boosts vegetative growth and root strength. Common for Paddy, Maize, and Ground Nuts.'
                },
                '17-17-17': {
                    'full_name': 'NPK 17-17-17',
                    'npk': '17-17-17',
                    'explanation': 'Fully balanced fertilizer (17% each of N, P, K). Versatile for all growth stages. Used for Sugarcane, Cotton, and Barley.'
                },
                '20-20': {
                    'full_name': 'NPK 20-20-0',
                    'npk': '20-20-0',
                    'explanation': 'Balanced Nitrogen and Phosphorus (20% each). Supports early growth and root development. Ideal for Millets, Pulses, and Oil seeds.'
                },
                '10-26-26': {
                    'full_name': 'NPK 10-26-26',
                    'npk': '10-26-26',
                    'explanation': 'Balanced fertilizer with low Nitrogen (10%), high Phosphorus (26%), and Potassium (26%). Supports flowering and fruiting. Common for Pulses and Barley.'
                }
            }
            
            details = fertilizer_details.get(fertilizer, {
                'full_name': fertilizer,
                'npk': 'Unknown',
                'explanation': 'No details available for this fertilizer.'
            })
            
            return {
                'name': fertilizer,
                'full_name': details['full_name'],
                'npk': details['npk'],
                'explanation': details['explanation']
            }
        except Exception as e:
            return {
                'name': 'Error',
                'full_name': 'Error',
                'npk': 'N/A',
                'explanation': f'Error in prediction: {str(e)}'
            }

    # Title and Header
    st.title("🌾 Crop & Fertilizer Recommendation System")
    st.markdown("Get personalized crop and fertilizer recommendations based on your soil and environmental conditions!", unsafe_allow_html=True)

    # Sidebar for Navigation within Main App
    app_mode = st.sidebar.selectbox("Choose Recommendation Type", ["Crop Recommendation", "Fertilizer Recommendation"])

    # Crop Recommendation Section
    if app_mode == "Crop Recommendation":
        st.header("Crop Recommendation")
        st.write("Enter the soil and environmental details below to get the best crop suggestion.")

        col1, col2 = st.columns(2)
        with col1:
            N = st.number_input("Nitrogen (N)", min_value=0, max_value=200, value=50)
            P = st.number_input("Phosphorus (P)", min_value=0, max_value=200, value=50)
            K = st.number_input("Potassium (K)", min_value=0, max_value=200, value=50)
            temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=25.0, step=0.1)
        with col2:
            humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=50.0, step=0.1)
            ph = st.number_input("pH Value", min_value=0.0, max_value=14.0, value=6.5, step=0.1)
            rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=100.0, step=0.1)

        if st.button("Recommend Crop"):
            crop = recommend_crop(N, P, K, temperature, humidity, ph, rainfall)
            if crop.startswith('Error'):
                st.error(crop)
            else:
                st.success(f"The recommended crop is: **{crop.capitalize()}**")

    # Fertilizer Recommendation Section
    elif app_mode == "Fertilizer Recommendation":
        st.header("Fertilizer Recommendation")
        st.write("Enter the details below to get the best fertilizer suggestion.")

        col1, col2 = st.columns(2)
        with col1:
            Temperature = st.number_input("Temperature (°C)", min_value=0, max_value=50, value=25)
            Humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=50.0, step=0.1)
            Moisture = st.number_input("Moisture (%)", min_value=0.0, max_value=100.0, value=40.0, step=0.1)
            Soil_Type = st.selectbox("Soil Type", ["Sandy", "Loamy", "Black", "Red", "Clayey"])
        with col2:
            Crop_Type = st.selectbox("Crop Type", ["Maize", "Sugarcane", "Cotton", "Tobacco", "Paddy", "Barley", "Wheat", "Millets", "Oil seeds", "Pulses", "Ground Nuts"])
            Nitrogen = st.number_input("Nitrogen", min_value=0, max_value=100, value=10)
            Potassium = st.number_input("Potassium", min_value=0, max_value=100, value=10)
            Phosphorous = st.number_input("Phosphorus", min_value=0, max_value=100, value=10)

        soil_dict = {"Sandy": 4, "Loamy": 2, "Black": 0, "Red": 3, "Clayey": 1}
        crop_dict_fert = {
            "Maize": 3, "Sugarcane": 8, "Cotton": 1, "Tobacco": 9, "Paddy": 6,
            "Barley": 0, "Wheat": 10, "Millets": 4, "Oil seeds": 5, "Pulses": 7, "Ground Nuts": 2
        }
        
        if st.button("Recommend Fertilizer"):
            soil_numeric = soil_dict[Soil_Type]
            crop_numeric = crop_dict_fert[Crop_Type]
            result = recommend_fertilizer(Temperature, Humidity, Moisture, soil_numeric, crop_numeric, Nitrogen, Potassium, Phosphorous)
            
            if result['name'] == 'Error':
                st.error(result['explanation'])
            else:
                st.success(f"Recommended Fertilizer: **{result['name']}**")
                st.info(f"**Full Name**: {result['full_name']}")
                st.info(f"**NPK Ratio**: {result['npk']}")
                st.write(f"**Details**: {result['explanation']}")

# Footer
st.markdown("---")
st.markdown(" ", unsafe_allow_html=True)