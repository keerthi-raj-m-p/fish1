#!/usr/bin/env python
# coding: utf-8

# In[6]:


import pandas as pd
import os

FILE_PATH = r"C:\Users\Admin\Desktop\kll\dataset4.xlsx"  # change name if needed

# Safety check
if not os.path.isfile(FILE_PATH):
    raise FileNotFoundError(f"File not found: {FILE_PATH}")

# Load file
if FILE_PATH.endswith(".csv"):
    data = pd.read_csv(FILE_PATH)
else:
    data = pd.read_excel(FILE_PATH)

print("Dataset loaded successfully")
print("Shape:", data.shape)
print(data.head())


# In[7]:


FEATURES = ['DO', 'TURBIDITY', 'TEMP', 'AMMONIA(mg/l)', 'PH']
TARGET = 'species'

data = data[FEATURES + [TARGET]]
data = data.dropna(subset=[TARGET])


# In[8]:


def normalize_species(s):
    items = [x.strip() for x in str(s).split(',')]
    cleaned = []
    tilapia = False

    for sp in items:
        if "tilapia" in sp.lower():
            tilapia = True
        else:
            cleaned.append(sp)

    if tilapia:
        cleaned.append("Tilapia")

    return sorted(set(cleaned))

data['species_list'] = data['species'].apply(normalize_species)
data['species_tuple'] = data['species_list'].apply(tuple)


# In[9]:


combo_map = {t: i for i, t in enumerate(data['species_tuple'].unique())}
id_to_species = {v: list(k) for k, v in combo_map.items()}

data['list_id'] = data['species_tuple'].apply(lambda x: combo_map[x])


# In[10]:


for list_id, species in id_to_species.items():
    print(f"List ID {list_id} → {species}")


# In[13]:


decoded_unique = data[['list_id']].drop_duplicates()
decoded_unique['decoded_species'] = decoded_unique['list_id'].apply(
    lambda x: id_to_species[x]
)

print(decoded_unique.head(20))


# In[16]:


list_id_counts = data['list_id'].value_counts()

print(list_id_counts)


# In[18]:


X = data[FEATURES]
y = data['list_id']


# In[19]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    shuffle=True
)


# In[20]:


from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=1,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)


# In[21]:


from sklearn.metrics import accuracy_score

y_pred = rf.predict(X_test)
print("Overall accuracy:", accuracy_score(y_test, y_pred))


# In[22]:


list_id_counts = data['list_id'].value_counts()
data['is_rare'] = data['list_id'].apply(lambda x: list_id_counts[x] < 2)

print(data[['list_id', 'is_rare']].value_counts())


# In[23]:


print("Number of classes seen by model:", len(rf.classes_))


# In[24]:


print("Number of unique list_id:", data['list_id'].nunique())


# In[25]:


print("ML Accuracy:", accuracy_score(y_test, rf.predict(X_test)))

# In[26]:


PREDATORS = {
    "walking catfish",
    "snakehead",
    "murrel",
    "barramundi",
    "asian seabass"
}


# In[27]:


SURFACE = {"Catla", "Silver Carp"}
MIDDLE  = {"Rohu", "Tilapia", "Pearlspot", "Milkfish", "Mullet"}
BOTTOM  = {"Mrigal", "Common Carp", "Catfish (Clarias)", "Pangasius", "Magur", "Singhi"}
VEG     = {"Grass Carp"}


# In[28]:


def remove_predators(species):
    kept, removed = [], []
    for s in species:
        if any(p in s.lower() for p in PREDATORS):
            removed.append(s)
        else:
            kept.append(s)
    return kept, removed


# In[29]:


def assign_groups(species):
    groups = {"surface": [], "middle": [], "bottom": [], "veg": []}

    for s in species:
        if s in SURFACE:
            groups["surface"].append(s)
        elif s in MIDDLE:
            groups["middle"].append(s)
        elif s in BOTTOM:
            groups["bottom"].append(s)
        elif s in VEG:
            groups["veg"].append(s)

    return groups


# In[30]:


def six_species(pond_depth="deep"):
    return {
        "Catla": "10–15%",
        "Silver Carp": "30–35%",
        "Rohu": "20–25%" if pond_depth=="deep" else "10%",
        "Mrigal": "15–20%",
        "Common Carp": "15–20%",
        "Grass Carp": "5–10%"
    }


# In[31]:


def five_species():
    return {
        "Silver Carp": "20–30%",
        "Catla": "10–15%",
        "Rohu": "15–20%",
        "Mrigal": "10–15%",
        "Common Carp": "15–20%"
    }


# In[32]:


def four_species(pond_depth="deep"):
    return {
        "Catla": "30–40%",
        "Rohu": "20–30%" if pond_depth == "deep" else "10–15%",
        "Mrigal": "15–20%",
        "Common Carp": "15–20%"
    }


# In[33]:


def three_species(use_common_carp=True):
    return {
        "Catla": "40%",
        "Rohu": "30%",
        "Common Carp" if use_common_carp else "Mrigal": "30%"
    }


# In[34]:


print("Six species:", six_species())
print("Five species:", five_species())
print("Four species (deep):", four_species("deep"))
print("Four species (shallow):", four_species("shallow"))
print("Three species:", three_species())


# In[35]:


def fallback(groups):
    base = {"surface":30, "middle":40, "bottom":30}
    active = {k:v for k,v in groups.items() if v and k!="veg"}
    total = sum(base[g] for g in active)

    result = {}
    for g, species in active.items():
        share = base[g]/total*100
        each = share/len(species)
        for s in species:
            result[s] = round(each,2)

    return result


# In[36]:


def decision_engine(ml_species, pond_depth="deep"):
    clean, removed = remove_predators(ml_species)

    if len(clean) == 0:
        return {"status":"NOT RECOMMENDED","reason":"Only predators"}

    groups = assign_groups(clean)
    s = set(clean)

    if {"Catla","Silver Carp","Rohu","Mrigal","Common Carp","Grass Carp"}.issubset(s):
        return {"system":"Six Species","ratio":six_species(pond_depth)}

    if {"Catla","Silver Carp","Rohu","Mrigal","Common Carp"}.issubset(s):
        return {"system":"Five Species","ratio":five_species_ratio()}

    if {"Catla","Rohu","Mrigal","Common Carp"}.issubset(s):
        return {"system":"Four Species","ratio":four_species_ratio(pond_depth)}

    if {"Catla","Rohu"}.issubset(s):
        return {"system":"Three Species","ratio":three_species_ratio()}

    if len(clean) >= 3:
        return {"system":"Fallback","ratio":fallback(groups)}

    return {"status":"NOT RECOMMENDED","reason":"Insufficient diversity"}


# In[37]:


import numpy as np

sample = np.array([[10.9, 63.7, 14.95, 0.1, 5.8]])

list_id = rf.predict(sample)[0]
ml_species = id_to_species[list_id]

final_output = decision_engine(ml_species)

print("ML species:", ml_species)
print("Decision:", final_output)


# In[40]:


def decision_engine(ml_species, pond_depth="deep"):
    # Step A: normalize already done earlier
    clean_species, removed_species = remove_predators(ml_species)

    # If nothing remains
    if len(clean_species) == 0:
        return {
            "status": "NOT RECOMMENDED",
            "reason": "Only predator species present",
            "removed_species": removed_species,
            "grouped_species": {},
            "final_ratio": {}
        }

    # Step B: group species
    groups = assign_groups(clean_species)
    species_set = set(clean_species)

    # Step C: ICAR priority systems
    if {"Catla","Silver Carp","Rohu","Mrigal","Common Carp","Grass Carp"}.issubset(species_set):
        return {
            "status": "RECOMMENDED",
            "system": "Six Species Culture System",
            "priority": 1,
            "removed_species": removed_species,
            "grouped_species": groups,
            "final_ratio": six_species(pond_depth)
        }

    if {"Catla","Silver Carp","Rohu","Mrigal","Common Carp"}.issubset(species_set):
        return {
            "status": "RECOMMENDED",
            "system": "Five Species Culture System",
            "priority": 2,
            "removed_species": removed_species,
            "grouped_species": groups,
            "final_ratio": five_species()
        }

    if {"Catla","Rohu","Mrigal","Common Carp"}.issubset(species_set):
        return {
            "status": "RECOMMENDED",
            "system": "Four Species Culture System",
            "priority": 3,
            "removed_species": removed_species,
            "grouped_species": groups,
            "final_ratio": four_species(pond_depth)
        }

    if {"Catla","Rohu"}.issubset(species_set):
        return {
            "status": "RECOMMENDED",
            "system": "Three Species Culture System",
            "priority": 4,
            "removed_species": removed_species,
            "grouped_species": groups,
            "final_ratio": three_species()
        }

    # Step D: fallback
    if len(clean_species) >= 3:
        return {
            "status": "RECOMMENDED",
            "system": "Fallback Composite (30:40:30)",
            "priority": 5,
            "removed_species": removed_species,
            "grouped_species": groups,
            "final_ratio": fallback(groups)
        }

    # Step E: not recommended
    return {
        "status": "NOT RECOMMENDED",
        "reason": "Insufficient species diversity",
        "removed_species": removed_species,
        "grouped_species": groups,
        "final_ratio": {}
    }


# In[41]:


def run_full_pipeline(sample, rf, id_to_species, pond_depth="deep"):
    # --- ML Prediction ---
    list_id = rf.predict(sample)[0]
    ml_species = id_to_species[list_id]

    # --- Decision Engine ---
    final_output = decision_engine(ml_species, pond_depth)

    # --- Printing ---
    print("\n==============================")
    print(" ML MODEL OUTPUT")
    print("==============================")
    print("Predicted list_id :", list_id)
    print("Predicted species :", ml_species)

    print("\n==============================")
    print(" REMOVED SPECIES (PREDATORS)")
    print("==============================")
    if final_output["removed_species"]:
        print(final_output["removed_species"])
    else:
        print("None")

    print("\n==============================")
    print(" GROUPED SPECIES")
    print("==============================")
    groups = final_output["grouped_species"]
    if groups:
        print("Surface feeders :", groups.get("surface", []))
        print("Middle feeders  :", groups.get("middle", []))
        print("Bottom feeders  :", groups.get("bottom", []))
        print("Vegetation feed :", groups.get("veg", []))
    else:
        print("No grouping available")

    print("\n==============================")
    print(" FINAL DECISION")
    print("==============================")
    print("Status :", final_output["status"])

    if final_output["status"] == "RECOMMENDED":
        print("System   :", final_output["system"])
        print("Priority :", final_output["priority"])
        print("\nStocking ratio:")
        for sp, ratio in final_output["final_ratio"].items():
            print(f"  {sp} → {ratio}")
    else:
        print("Reason :", final_output["reason"])

    print("==============================\n")

    return final_output


# In[42]:


sample = np.array([[10.9, 63.7, 14.95, 0.1, 5.8]])

output = run_full_pipeline(
    sample=sample,
    rf=rf,
    id_to_species=id_to_species,
    pond_depth="deep"   # or "shallow"
)


# In[44]:




sample = np.array([[7.8, 53.6, 18.3, 13.6, 6]])

output = run_full_pipeline(
    sample=sample,
    rf=rf,
    id_to_species=id_to_species,
    pond_depth="deep"   # or "shallow"
)


# In[45]:


sample = np.array([[5.7, 130.3, 25.9, 0.4, 6.8]])

output = run_full_pipeline(
    sample=sample,
    rf=rf,
    id_to_species=id_to_species,
    pond_depth="deep"   # or "shallow"
)


# In[46]:


sample = np.array([[5.3, 111.6, 21.36, 0.4, 6.5]])

output = run_full_pipeline(
    sample=sample,
    rf=rf,
    id_to_species=id_to_species,
    pond_depth="deep"   # or "shallow"
)


# In[47]:


sample = np.array([[3.9, 138.9, 24.01, 0.3, 6.1]])

output = run_full_pipeline(
    sample=sample,
    rf=rf,
    id_to_species=id_to_species,
    pond_depth="deep"   # or "shallow"
)


# In[48]:


import matplotlib.pyplot as plt

plt.figure(figsize=(7,4))
plt.barh(FEATURES, rf.feature_importances_)
plt.xlabel("Importance Score")
plt.ylabel("Water Parameters")
plt.title("Feature Importance in Fish Survival Prediction")
plt.tight_layout()
plt.show()


# In[49]:


list_id_counts = data['list_id'].value_counts()

plt.figure(figsize=(8,4))
list_id_counts.head(15).plot(kind='bar')
plt.xlabel("List ID (Species Combination)")
plt.ylabel("Number of Samples")
plt.title("Distribution of Decoded Species Combinations")
plt.tight_layout()
plt.show()


# In[50]:


plt.figure(figsize=(6,4))
plt.scatter(data['TEMP'], data['DO'], alpha=0.5)
plt.xlabel("Temperature (°C)")
plt.ylabel("Dissolved Oxygen (mg/L)")
plt.title("Relationship between Temperature and DO")
plt.tight_layout()
plt.show()


# In[52]:


# Safe access to grouped species
groups = final_output.get("grouped_species", {})

group_counts = {
    "Surface": len(groups.get("surface", [])),
    "Middle": len(groups.get("middle", [])),
    "Bottom": len(groups.get("bottom", [])),
}

# Only plot if at least one group has species
if sum(group_counts.values()) > 0:
    plt.figure(figsize=(5,4))
    plt.bar(group_counts.keys(), group_counts.values())
    plt.xlabel("Feeding Group")
    plt.ylabel("Number of Species")
    plt.title("Feeding Group Distribution (Post-ML Decision)")
    plt.tight_layout()
    plt.show()
else:
    print("Feeding group plot skipped (NOT RECOMMENDED case)")


# In[53]:


# Get prediction probabilities
proba = rf.predict_proba(sample)[0]
classes = rf.classes_

# Top 5 predictions
top_k = 5
top_indices = np.argsort(proba)[-top_k:][::-1]

top_probs = proba[top_indices]
top_labels = [id_to_species[classes[i]] for i in top_indices]

# Plot
plt.figure(figsize=(7,4))
plt.bar(range(len(top_probs)), top_probs)
plt.xticks(range(len(top_probs)),
           [", ".join(lbl) for lbl in top_labels],
           rotation=45, ha="right")
plt.ylabel("Prediction Probability")
plt.title("Top-5 ML Prediction Confidence")
plt.tight_layout()
plt.show()


# In[54]:


system_counts = {
    "Six Species": 0,
    "Five Species": 0,
    "Four Species": 0,
    "Three Species": 0,
    "Fallback": 0,
    "Not Recommended": 0
}

# Run decision engine on all rows (simulation)
for list_id in data['list_id'].unique():
    species = id_to_species[list_id]
    result = decision_engine(species)

    if result["status"] != "RECOMMENDED":
        system_counts["Not Recommended"] += 1
    else:
        system = result["system"]
        if "Six" in system:
            system_counts["Six Species"] += 1
        elif "Five" in system:
            system_counts["Five Species"] += 1
        elif "Four" in system:
            system_counts["Four Species"] += 1
        elif "Three" in system:
            system_counts["Three Species"] += 1
        else:
            system_counts["Fallback"] += 1

# Plot
plt.figure(figsize=(7,4))
plt.bar(system_counts.keys(), system_counts.values())
plt.xticks(rotation=30)
plt.ylabel("Number of Occurrences")
plt.title("Distribution of Culture System Recommendations")
plt.tight_layout()
plt.show()


# In[ ]:



