import requests

url = "https://api.themoviedb.org/3/movie/550"
params = {"api_key": "YOUR_KEY"}

print(requests.get(url, params=params).json()["title"])
