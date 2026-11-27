from setuptools import setup

setup(
    name='memory-anchors',
    version='0.1.0',
    description='Memory-augmented Anchor explanations',
    license='BSD',
    packages=['anchorx'],
    python_requires='>=3.8',
    install_requires=[
        'numpy',
        'scipy',
        'lime',
        'scikit-learn>=0.22',
    ],
    extras_require={
        'text': ['spacy', 'torch', 'transformers'],
        'image': ['scikit-image'],
        'notebook': ['IPython'],
    },
    package_data={'anchorx': ['bundle.js']},
    include_package_data=True,
    zip_safe=False,
)
