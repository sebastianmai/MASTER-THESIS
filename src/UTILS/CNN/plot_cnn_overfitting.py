import matplotlib.pyplot as plt
import pandas as pd
import os 

dir_path = os.path.dirname(os.path.realpath(__file__))
os.chdir(dir_path)

tain_loss_new = "./test_classifier_sequence_new_1s_train.csv"
val_loss_new = "./test_classifier_sequence_new_1s.csv"
tain_loss_old = "./test_classifier_sequence_old_1s_train.csv"
val_loss_old = "./test_classifier_sequence_old_1s.csv"

tln = pd.read_csv(tain_loss_new)
vln = pd.read_csv(val_loss_new)

tlo = pd.read_csv(tain_loss_old)
vlo = pd.read_csv(val_loss_old)

# plot for train val loss new
plt.figure(figsize=(10,5))
plt.plot(tln['Step'], tln['Value'], color="blue", label="train loss")
plt.plot(vln['Step'], vln['Value'], color="red", label="val loss")
plt.xlabel("Steps")
plt.ylabel("Loss")
plt.legend()
plt.title("Train and validation loss for the new CNN architecture")
plt.tight_layout()
plt.savefig("./overfit_new.pdf", format="pdf")
plt.close()

# plot for train val loss new
plt.figure(figsize=(10,5))
plt.plot(tlo['Step'], tlo['Value'], color="blue", label="train loss")
plt.plot(vlo['Step'], vlo['Value'], color="red", label="val loss")
plt.xlabel("Steps")
plt.ylabel("Loss")
plt.legend()
plt.title("Train and validation loss for the old CNN architecture")
plt.tight_layout()
plt.savefig("./overfit_old.pdf", format="pdf")
plt.close()



