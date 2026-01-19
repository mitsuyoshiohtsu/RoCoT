cd ..
mkdir -p deepglobe
cd deepglobe

curl -L -o deepglobe-land-cover-classification-dataset.zip \
  https://www.kaggle.com/api/v1/datasets/download/balraj98/deepglobe-land-cover-classification-dataset

sudo apt-get update
sudo apt-get install -y zip unzip

unzip deepglobe-land-cover-classification-dataset.zip
rm -f deepglobe-land-cover-classification-dataset.zip

cd ../RoCoT
