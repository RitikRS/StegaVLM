import kagglehub

path = kagglehub.dataset_download(
    "marcozuppelli/stegoimagesdataset"
)

print("Dataset downloaded to:", path)