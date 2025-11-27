from pyproj import Transformer

rect2wgs = Transformer.from_crs("epsg:6691", "epsg:4326", always_xy=True)
latc, lngc = (42.56, 140.80)
yobs, xobs = -2.6108117908453568, 1.1862201560061076
xc, yc = rect2wgs.transform(lngc, latc, direction="INVERSE")
lng, lat = rect2wgs.transform(xc+xobs, yc+yobs)
print(lat, lng)