## Paired Concentric Coordinates Explorer

An interactive Streamlit application for exploring and comparing Concentric Coordinates (CoC) and Paired Concentric Coordinates (PCoC) across multiple datasets.

The application allows users to visualize multidimensional data, filter records, adjust coordinate rotations, select individual records, and compare the visual complexity of CoC and PCoC.

**1. Requirements**

Before setting up the application, make sure you have:

- Python installed.

- pip, Python's package installer.

- An internet connection for downloading the Seeds and Glass datasets.

The application uses the following Python libraries:

- Streamlit

- Pandas

- NumPy

- Matplotlib

- Pillow

**2. Project Structure**

Make sure all required project files and folders are in the same main directory.
```
Paired-Concentric-Coordinates/
│
├── app.py
├── pcoc_iris.py
├── fisher_iris.csv
│
└── pcoc_picture/
    └── index.html
```
Note: These are the minimum files needed 

The pcoc_iris.py file contains the coordinate calculation and drawing functions imported by the application.

The fisher_iris.csv file contains the local Iris dataset. (The other datasets are downloaded from the internet)

The pcoc_picture folder contains the custom Streamlit component used to make visualization lines and points clickable. All three are required for the application to work correctly.

**3. Download the Project**
   
Download the project files and extract them into a folder on your computer.

In a terminal navigate to the project folder

**4. Create a Virtual Environment**

It is recommended to use a virtual environment so the application's dependencies do not interfere with other Python projects.

Create the environment:

Windows:

`python -m venv venv`

macOS / Linux:

`python3 -m venv venv`

Activate the environment:

Windows (Command Prompt):

`venv\Scripts\activate`

Windows (PowerShell):

`.\venv\Scripts\Activate.ps1`

macOS / Linux:

`source venv/bin/activate`

Once activated, your terminal should indicate that the virtual environment is active.

**5. Install Dependencies**

Install the required Python libraries using pip:

`pip install streamlit pandas numpy matplotlib pillow`

If you have the requirements.txt in the main project folder, you can instead run:

`pip install -r requirements.txt`

These packages provide the application's interface, data processing, coordinate visualization, and image handling functionality.

**6. Run the Application**

From the main project directory, run:

`streamlit run app.py`

Streamlit will start a local web server and display a URL in the terminal.

Open the local URL in your browser. It will usually be:

http://localhost:8501

The Paired Concentric Coordinates Explorer should now be running on your computer.

**7. Available Datasets**

The application currently supports three datasets:

| Dataset | Dimensions | Records |
| :--- | :---: | :---: |
| Iris | 4 | 150 |
| Seeds | 7 | 210 |
| Glass | 9 | 214 |

Iris: Loaded from the local fisher_iris.csv file.

Seeds: Downloaded from the UCI Machine Learning Repository.

Glass: Downloaded from the UCI Machine Learning Repository.

An internet connection is required when loading the Seeds and Glass datasets.

**8. Application Features**

Once the application is running, you can:

- Compare CoC and PCoC visualizations side by side.

- Display CoC or PCoC individually.

- Display the third visualization level, which reduces each record to one point.

- Filter records by class and attribute ranges.

- Rotate the entire coordinate visualization.

- Adjust the angular span and reverse the angular direction.

- Rotate individual attribute circles.

- Automatically align a selected record into a straight line.

- Customize class colors and the highlighted record color.

- Click visualization lines or points to select individual records.

- View the original values of a selected record.

- Compare the number of points and connecting segments used by CoC and PCoC.

Note: The third visualization level is not lossless. Pairing the PCoC points again reduces each record to one point, which means different records may overlap.
   






