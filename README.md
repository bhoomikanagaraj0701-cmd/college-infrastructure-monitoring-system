# College Infrastructure Monitoring System – CampusFix

## Project Overview

CampusFix is a web-based College Infrastructure Monitoring System designed to help students report damaged campus facilities and help administrators manage maintenance complaints.

Students can submit complaints with photographs and location details. Administrators can review complaints, update repair status, assign deadlines and monitor overdue maintenance work.

## Features

### Student Dashboard
- Student login
- Submit infrastructure complaints
- Upload photographs
- Select asset category and severity
- Enter building, floor and room details
- View submitted complaints
- Track complaint status using Ticket ID

### Admin Dashboard
- Admin login
- View all complaints
- View uploaded photographs
- Filter complaints
- Update complaint status
- Assign maintenance deadlines
- View overdue complaints
- Receive in-app overdue notifications

### Computer Vision
- OpenCV image preprocessing
- Image resizing
- Grayscale conversion

Note: The current version performs image preprocessing. Trained AI-based damage detection is a future enhancement.

## Technologies Used
- Python
- Flask
- HTML
- CSS
- OpenCV
- NumPy
- SQLite

## Project Workflow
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

## Future Enhancements
- YOLO-based asset detection
- AI-based damage classification
- Campus map integration
- GPS location support
- Email and SMS notifications

## Project Status
Academic Mini Project – Prototype

## Installation

```bash
python -m venv venv
```

Windows activation:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run:

```bash
python app.py
```

Open http://127.0.0.1:5000/ in your browser.
