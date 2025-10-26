import pickle
from sklearn import __version__ as skl_ver
print("sklearn version:", skl_ver)

# model is trained elsewhere and present as `model`
with open("D:\\voc\\voc_backend\\voc_model.pkl", "wb") as f:
    pickle.dump(model, f)
