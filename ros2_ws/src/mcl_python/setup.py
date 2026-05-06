from setuptools import find_packages, setup
import os
import glob

package_name = 'mcl_python'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name, glob.glob('maps/*.png')),

    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='alejandro-rodriguez',
    maintainer_email='alejandrordzdb@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'mcl_node = mcl_python.mcl_node:main',
            'mcl_python = mcl_python.mcl_python:main',
        ],
    },
)
