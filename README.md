College Infrastructure Monitoring System – CampusFix

1. Project Overview

CampusFix is a web-based College Infrastructure Monitoring System designed to help students report damaged campus facilities and help administrators manage maintenance complaints.

Students can submit complaints with photographs and location details. Administrators can review complaints, update repair status, assign deadlines and monitor overdue maintenance work.

2. Features

2.1 Student Dashboard

- Student login
- Submit infrastructure complaints
- Upload photographs
- Select asset category and severity
- Enter building, floor and room details
- View submitted complaints
- Track complaint status using Ticket ID

2.2 Admin Dashboard

- Admin login
- View all complaints
- View uploaded photographs
- Filter complaints
- Update complaint status
- Assign maintenance deadlines
- View overdue complaints
- Receive in-app overdue notifications

2.3 Computer Vision

- OpenCV image preprocessing
- Image resizing
- Grayscale conversion

Note: The current version performs image preprocessing. Trained AI-based damage detection is a future enhancement.

3. Technologies Used

- Python
- Flask
- HTML
- CSS
- OpenCV
- NumPy
- SQLite

4. Project Workflow

1. Student logs in.
2. Student submits an infrastructure complaint.
3. Student uploads a photograph.
4. OpenCV processes the image.
5. Complaint details are stored in SQLite.
6. Admin reviews the complaint.
7. Admin updates the maintenance status.
8. System checks maintenance deadlines.
9. Admin receives overdue alerts.
10. Student tracks the complaint.

5. Future Enhancements

- YOLO-based asset detection
- AI-based damage classification
- Campus map integration
- GPS location support
- Email and SMS notifications

6. Project Status

Academic Mini Project – Prototype

7. Installation and Execution

Step 1: Create a Virtual Environment

python -m venv venv

Step 2: Activate the Virtual Environment (Windows)

.\venv\Scripts\Activate.ps1

Step 3: Install Dependencies

pip install -r requirements.txt

Step 4: Run the Application

python app.py

Step 5: Open the Application

Open the following URL in your browser:

http://127.0.0.1:5000/
