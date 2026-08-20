import mygene

gene_id = "ENSG00000007375"

mg = mygene.MyGeneInfo()

result = mg.querymany(
    [gene_id],
    scopes="ensembl.gene",
    fields="symbol,name",
    species="human",
    verbose=False
)

print(result)