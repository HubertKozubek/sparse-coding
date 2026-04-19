class DictionaryModel(nn.Module):
    
    # $$ \min_{\mathbf{D}} \frac{1}{T} \sum^T_{t=1} \min_{\mathbf{h}^{(t)}} \frac{1}{2} ||x^{(t)} - \mathbf{D}\mathbf{h}^{(t)}||^2_2 + \lambda||\mathbf{h}^{(t)}||_1 $$
    
    def __init__(self, dict_size, in_features):
        super(DictionaryModel, self).__init__()
        self.dict_size = dict_size
        self.in_features = in_features
        
        self.D = nn.Parameter(torch.randn(in_features, dict_size))
        self.normalize()

    def forward(self, z):
        return self.D @ z

    def normalize(self):
        pass